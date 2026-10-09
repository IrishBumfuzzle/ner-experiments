"""Regression tests for audit fixes in the production loop and LLM / KG helpers
(active_learning, llm_client, agreement, scheduler, kg, bootstrapper,
scripts/llm_gold/gold_data). Never touches products.csv."""

import argparse
import http.client
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import EntityTaxonomy, PipelineConfig
from ecommerce_ner.data_loader import ProductRecord
from ecommerce_ner.trainer import EcommerceNERTrainer

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "llm_gold"

TITLES = [
    ("Spigen Tough Armor Designed for iPhone 14 Pro Max Case - Black", "Spigen"),
    ("OtterBox Defender Series Case for Samsung Galaxy S22 Ultra, Black", "OtterBox"),
    ("JETech Screen Protector for iPhone 13, Tempered Glass Film, 3-Pack", "JETech"),
    ("Anker Power Bank 20000mAh Portable Charger with USB-C Cable", "Anker"),
    ("Silicone Sport Band Compatible with Apple Watch Band, Pink", ""),
    ("ESR Clear Case for iPad Air 5, Slim Hard PC Back Cover", "ESR"),
    ("Belkin Wireless Charger Stand for iPhone 15 Pro, White", "Belkin"),
    ("Caseology Leather Wallet Case for Google Pixel 8, Brown", "Caseology"),
    ("UGREEN Car Mount Phone Holder for Galaxy A54, Black", "UGREEN"),
    ("Poetic Rugged Case for OnePlus 11, Shockproof TPU Bumper, Blue", "Poetic"),
]


@pytest.fixture(scope="module")
def records():
    rng = np.random.default_rng(0)
    return [ProductRecord(parent_asin=f"P{i:03d}", title=t, brand=b, main_category="Cell Phones & Accessories",
                          embedding=rng.standard_normal(768).astype(np.float32))
            for i, (t, b) in enumerate(TITLES)]


@pytest.fixture(scope="module")
def model_dir(records, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("prodfix")
    cfg = PipelineConfig(output_dir=tmp / "data", models_dir=tmp / "models", latest_model_dir=tmp / "models/latest")
    boot = SilverAnnotationBootstrapper(config=cfg)
    items = [{"text": r.title, "entities": [list(e) for e in boot.extract_spans(r.title, brand_hint=r.brand)]}
             for r in records]
    EcommerceNERTrainer(cfg).train(items, val_data=items, n_epochs=2, output_dir=cfg.latest_model_dir)
    return cfg.latest_model_dir


def _orch(tmp_path, model_dir):
    from ecommerce_ner.active_learning import ActiveLearningOrchestrator
    cfg = PipelineConfig(output_dir=tmp_path / "d", models_dir=model_dir.parent, latest_model_dir=model_dir)
    return ActiveLearningOrchestrator(cfg)


# --------------------------------------------------------------------------- id 4: Studio push


def test_run_cycle_push_does_not_overwrite_strategy_queue(tmp_path, model_dir, records, monkeypatch):
    from ecommerce_ner import active_learning as al

    def refresh_must_not_be_called(**kw):
        raise AssertionError("run_cycle must not POST /api/candidates/refresh (overwrites the queue with hybrid)")

    pings = []
    monkeypatch.setattr(al, "push_candidates_to_studio", refresh_must_not_be_called)
    monkeypatch.setattr(al, "ping_studio", lambda host, port: pings.append((host, port)) or {})
    orch = _orch(tmp_path, model_dir)
    res = orch.run_cycle(n_samples=3, strategy="uncertainty", records=records, push_to_studio=True,
                         queue_output=tmp_path / "elsewhere" / "q.json")
    assert pings == [("127.0.0.1", 8000)]
    studio_queue = json.loads((orch.config.output_dir / "active_learning_queue.json").read_text())
    assert studio_queue == json.loads(Path(res.queue_path).read_text())
    assert len(studio_queue) == 3 and all(q["strategy"] == "uncertainty" for q in studio_queue)


# --------------------------------------------------------------------------- ids 5 + 12: pool exclusion


def _write_gold(output_dir: Path, name: str, items):
    (output_dir / "gold").mkdir(parents=True, exist_ok=True)
    (output_dir / "gold" / name).write_text(json.dumps(items))


def test_sample_pool_excludes_heldout_and_labelled(tmp_path, model_dir, records):
    orch = _orch(tmp_path, model_dir)
    out = orch.config.output_dir
    _write_gold(out, "gold_test.json", [{"parent_asin": records[0].parent_asin, "text": "x"}])
    # Dev item matched by title only (different ASIN for the same product text).
    _write_gold(out, "gold_dev.json", [{"parent_asin": "OTHER", "text": records[1].title}])
    _write_gold(out, "gold_train.json", [{"parent_asin": records[2].parent_asin, "text": records[2].title}])
    (out / "human_annotations.json").write_text(json.dumps([{"parent_asin": records[3].parent_asin,
                                                             "text": records[3].title, "action": "skipped"}]))
    cands = orch.sample_pool(n_samples=len(records), strategy="uncertainty", records=records,
                             exclude_asins={records[4].parent_asin})
    got = {c.parent_asin for c in cands}
    assert got == {r.parent_asin for r in records[2:]} - {records[3].parent_asin, records[4].parent_asin}


def test_deterministic_strategy_does_not_requeue_labelled_items(tmp_path, model_dir, records):
    orch = _orch(tmp_path, model_dir)
    first = orch.sample_pool(n_samples=4, strategy="uncertainty", records=records)
    (orch.config.output_dir / "human_annotations.json").write_text(json.dumps(
        [{"parent_asin": c.parent_asin, "text": c.text, "entities": [], "action": "approved"} for c in first]))
    second = orch.sample_pool(n_samples=4, strategy="uncertainty", records=records)
    assert not {c.parent_asin for c in first} & {c.parent_asin for c in second}


def test_run_cycle_never_trains_on_heldout_items(tmp_path, model_dir, records, monkeypatch):
    from ecommerce_ner import active_learning as al

    class Stop(Exception):
        pass

    seen = {}

    def capture(annotations, output_path, nlp=None, actions=al.TRAINABLE_ACTIONS):
        seen["asins"] = [a.get("parent_asin") for a in annotations]
        raise Stop

    monkeypatch.setattr(al, "annotations_to_docbin", capture)
    orch = _orch(tmp_path, model_dir)
    _write_gold(orch.config.output_dir, "gold_test.json", [{"parent_asin": "GT1", "text": "Gold test title"}])
    anns = [{"parent_asin": "GT1", "text": "Gold test title", "entities": [], "action": "approved"},
            {"parent_asin": "NEW", "text": "Nillkin Case for Galaxy S23", "entities": [], "action": "approved"}]
    with pytest.raises(Stop):
        orch.run_cycle(n_samples=2, strategy="uncertainty", records=records, annotations=anns)
    assert seen["asins"] == ["NEW"]


# --------------------------------------------------------------------------- ids 11 + 27: LLM client


def _ok_response(content):
    return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def test_llm_client_retries_incomplete_read_and_wraps_null_message():
    from ecommerce_ner.llm_client import LLMError, OpenAICompatibleClient

    calls = []

    def flaky(url, body, headers, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b"partial")
        return _ok_response('{"v": []}')

    client = OpenAICompatibleClient("http://llm", retries=2, transport=flaky, sleep=lambda s: None)
    assert client.chat_json([{"role": "user", "content": "hi"}]) == {"v": []} and len(calls) == 2

    def null_message(url, body, headers, timeout):
        return {"choices": [{"message": None}]}

    client = OpenAICompatibleClient("http://llm", retries=1, transport=null_message, sleep=lambda s: None)
    with pytest.raises(LLMError):
        client.chat_json([{"role": "user", "content": "hi"}])


def test_parse_json_content_ignores_trailing_prose_with_braces():
    from ecommerce_ner.llm_client import parse_json_content
    text = '```json\n{"v": [{"i": 0}], "m": []}\n```\nLet me know if {anything} else.'
    assert parse_json_content(text) == {"v": [{"i": 0}], "m": []}
    assert parse_json_content('{"a": 1}\n{"a": 2}') == {"a": 1}
    assert parse_json_content('Sure {not json}: {"a": {"b": 2}} done}') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        parse_json_content("no object {here")


# --------------------------------------------------------------------------- id 24: agreement sample size


@pytest.mark.parametrize("n_cats", [3, 7])
def test_double_label_sample_has_exactly_n_items(tmp_path, n_cats):
    from ecommerce_ner.agreement import export_double_label_sample
    gold = [{"parent_asin": f"C{c}-{i}", "text": f"t{c} {i}", "category": f"cat{c}", "entities": []}
            for c in range(n_cats) for i in range(40)]
    queue = json.loads(export_double_label_sample(gold, tmp_path / "q.json", n=100).read_text())
    assert len(queue) == 100 and len({q["parent_asin"] for q in queue}) == 100
    assert {q["category"] for q in queue} == {f"cat{c}" for c in range(n_cats)}
    small = json.loads(export_double_label_sample(gold[:5], tmp_path / "s.json", n=100).read_text())
    assert len(small) == 5


# --------------------------------------------------------------------------- id 25: scheduler


def test_scheduler_min_new_zero_without_annotations_waits(tmp_path):
    from ecommerce_ner.scheduler import CycleScheduler

    class FakeOrchestrator:
        config = PipelineConfig(output_dir=tmp_path)

        def run_cycle(self, annotations=None, **kw):
            raise AssertionError("a full cycle must not run without new annotations")

    (tmp_path / "active_learning_queue.json").write_text("[]")
    sched = CycleScheduler(FakeOrchestrator(), min_new_annotations=0)
    assert sched.tick()["action"] == "waiting"


def test_scheduler_skips_heldout_annotations(tmp_path):
    from ecommerce_ner.scheduler import CycleScheduler

    class FakeOrchestrator:
        config = PipelineConfig(output_dir=tmp_path)

    _write_gold(tmp_path, "gold_dev.json", [{"parent_asin": "GD1", "text": "dev title"}])
    (tmp_path / "human_annotations.json").write_text(json.dumps([
        {"parent_asin": "GD1", "text": "dev title", "entities": [], "action": "approved", "timestamp": 1.0},
        {"parent_asin": "N1", "text": "new title", "entities": [], "action": "approved", "timestamp": 2.0}]))
    sched = CycleScheduler(FakeOrchestrator())
    assert [a["parent_asin"] for a in sched.new_annotations()] == ["N1"]


# --------------------------------------------------------------------------- id 26: KG normalisation


def test_kg_normalisation_lens_and_elliptical_devices():
    from ecommerce_ner.kg import KGNormalizer
    n = KGNormalizer()
    assert n.normalize_product_type("Camera Lens") == "Camera Lens"
    assert n.normalize_product_type("Lens") == "Lens"
    assert n.normalize_product_type("Bow Ties") == "Bow Tie"
    assert n.normalize_product_type("Batteries") == "Battery"
    assert n.normalize_product_type("Cases") == "Case"
    assert n.normalize_devices(["AirPods 3", "Pro 2"]) == [["AirPods 3"], ["AirPods Pro 2"]]
    assert n.normalize_devices(["iPad Pro 12.9", "11"]) == [["iPad Pro 12.9"], ["iPad Pro 11"]]
    assert n.normalize_devices(["Galaxy Note 20", "S21"]) == [["Galaxy Note 20"], ["Galaxy S21"]]
    # Unchanged behaviour
    assert n.normalize_devices(["iPhone 12/12 Pro", "Pro Max"]) == [["iPhone 12", "iPhone 12 Pro"],
                                                                    ["iPhone 12 Pro Max"]]
    assert n.normalize_devices(["Galaxy Tab S7", "S8"]) == [["Galaxy Tab S7"], ["Galaxy Tab S8"]]


# --------------------------------------------------------------------------- id 28: TECH_SPEC regex


def test_tech_spec_regex_skips_n_in_1_and_spaced_single_letter_units():
    ext = SilverAnnotationBootstrapper(PipelineConfig(taxonomy=EntityTaxonomy(extended=True)))
    base = SilverAnnotationBootstrapper(PipelineConfig())

    def specs(b, text):
        return [text[s:e] for s, e, lab in b.extract_spans(text) if lab == "TECH_SPEC"]

    assert specs(ext, "Anker 2 in 1 USB C Charger 20W Black") == ["20W"]
    assert specs(ext, "Pack of 2 A Batteries") == []
    assert specs(ext, "3-in-1 Cable 6 ft, 27in Monitor 144Hz") == ["6 ft", "27in", "144Hz"]
    assert specs(base, "Anker 2 in 1 USB C Charger 20W Black") == []


# --------------------------------------------------------------------------- id 30: gold alignment


def _gold_data():
    spec = importlib.util.spec_from_file_location("gold_data_prod_fix", SCRIPTS / "gold_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_align_mentions_rejects_mid_word_matches():
    gd = _gold_data()
    text = "Band for Galaxy Watch 3 41mm/Galaxy Watch 42mm, Coverage Cover"
    spans, unaligned = gd.align_mentions(text, [
        {"text": "Galaxy Watch 4", "label": "COMPATIBLE_DEVICE"},  # hallucinated prefix of "Galaxy Watch 42mm"
        {"text": "42", "label": "COMPATIBLE_DEVICE"},             # inside "42mm"
        {"text": "Cover", "label": "PRODUCT_TYPE"},               # must skip "Coverage"
    ])
    assert [(text[s:e], lab) for s, e, lab in spans] == [("Cover", "PRODUCT_TYPE")]
    assert spans[0][0] == text.rindex("Cover")
    assert [m["text"] for m in unaligned] == ["Galaxy Watch 4", "42"]
    # Punctuation-bounded mentions still align.
    spans, unaligned = gd.align_mentions("Case for iPhone 14/13/12", [{"text": "13", "label": "COMPATIBLE_DEVICE"}])
    assert spans == [(19, 21, "COMPATIBLE_DEVICE")] and not unaligned


def test_finalize_flags_pass_b_unaligned_mentions(tmp_path):
    gd = _gold_data()
    text = "Spigen Case for iPhone 14"
    (tmp_path / "gold_inputs.jsonl").write_text(json.dumps(
        {"id": "X1", "text": text, "split": "unit", "source": "random"}) + "\n")
    ents = [{"text": "Spigen", "label": "BRAND"}, {"text": "Case", "label": "PRODUCT_TYPE"}]
    (tmp_path / "raw_pass_a.jsonl").write_text(json.dumps({"id": "X1", "entities": ents}) + "\n")
    (tmp_path / "raw_pass_b.jsonl").write_text(json.dumps(
        {"id": "X1", "entities": ents + [{"text": "Pixel 8", "label": "COMPATIBLE_DEVICE"}]}) + "\n")
    gd.cmd_finalize(argparse.Namespace(out_dir=str(tmp_path), work_dir=str(tmp_path), inputs="gold_inputs.jsonl",
                                       only_split="unit", meta="none.jsonl"))
    item = json.loads((tmp_path / "gold_unit.json").read_text())[0]
    assert item["llm_agreement"] == 1.0 and item["needs_review"] is True
