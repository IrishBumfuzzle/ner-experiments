"""Regression tests for the study-harness audit fixes (findings 6/16, 7, 10, 13,
14, 15, 17, 18, 19, 20, 21, 22). Small fixtures only -- never touches products.csv."""

import json
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import ProductRecord
from ecommerce_ner.trainer import EcommerceNERTrainer

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(EXPERIMENTS))

import level2_samplers as l2  # noqa: E402
import level3_systems as l3  # noqa: E402
import make_report  # noqa: E402

TITLES = [
    ("Spigen Tough Armor Designed for iPhone 14 Pro Max Case - Black", "Spigen", "Cell Phones & Accessories"),
    ("OtterBox Defender Series Case for Samsung Galaxy S22 Ultra, Black", "OtterBox", "Cell Phones & Accessories"),
    ("JETech Screen Protector for iPhone 13, Tempered Glass Film, 3-Pack", "JETech", "Cell Phones & Accessories"),
    ("Anker Power Bank 20000mAh Portable Charger with USB-C Cable", "Anker", "All Electronics"),
    ("Silicone Sport Band Compatible with Apple Watch Band, Pink", "", "AMAZON FASHION"),
    ("ESR Clear Case for iPad Air 5, Slim Hard PC Back Cover", "ESR", "Computers"),
    ("Belkin Wireless Charger Stand for iPhone 15 Pro, White", "Belkin", "All Electronics"),
    ("Caseology Leather Wallet Case for Google Pixel 8, Brown", "Caseology", "Cell Phones & Accessories"),
    ("UGREEN Car Mount Phone Holder for Galaxy A54, Black", "UGREEN", "Automotive"),
    ("Poetic Rugged Case for OnePlus 11, Shockproof TPU Bumper, Blue", "Poetic", "Cell Phones & Accessories"),
    ("Speck Presidio Clear Case for iPhone 12 Pro, Crystal Clear", "Speck", "Cell Phones & Accessories"),
    ("PopSockets Phone Grip with Expanding Kickstand, Rose Gold", "PopSockets", "Cell Phones & Accessories"),
]


@pytest.fixture(scope="module")
def records():
    rng = np.random.default_rng(0)
    return [ProductRecord(parent_asin=f"A{i:03d}", title=t, brand=b, main_category=c, rating_number=10 * (i + 1),
                          embedding=rng.standard_normal(768).astype(np.float32))
            for i, (t, b, c) in enumerate(TITLES)]


@pytest.fixture(scope="module")
def gold_items(records):
    boot = SilverAnnotationBootstrapper(config=PipelineConfig())
    return [{"parent_asin": r.parent_asin, "text": r.title, "brand_hint": r.brand, "category": r.main_category,
             "entities": [list(e) for e in boot.extract_spans(r.title, brand_hint=r.brand)]} for r in records]


@pytest.fixture(scope="module")
def tiny_model(gold_items, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tiny")
    cfg = PipelineConfig(output_dir=tmp / "data", models_dir=tmp / "models", latest_model_dir=tmp / "models/latest")
    model, _ = EcommerceNERTrainer(cfg).train(gold_items, val_data=gold_items, n_epochs=3,
                                              output_dir=cfg.latest_model_dir, seed=0)
    return model


@pytest.fixture(scope="module")
def sim_cache(tmp_path_factory):
    """Start-model cache shared by the simulation tests (same seed set -> trained once)."""
    return tmp_path_factory.mktemp("start_models")


def _sim_data(records, gold_items):
    from ecommerce_ner.simulation import GoldData
    return GoldData(pool=gold_items[:10], dev=gold_items[10:], test=gold_items[10:],
                    records={r.parent_asin: r for r in records})


def _random_pick(records, n, text_field="title"):
    from ecommerce_ner.al_strategies import RandomSampler
    return RandomSampler(None, random_state=0).sample(records, n, text_field=text_field)


# --------------------------------------------------------------------------- 7: start-model cache


def _fake_train(model, calls, delay=0.0, fail=False):
    def train(self, train_data, val_data=None, model_=None, n_epochs=None, batch_size=None, dropout=None,
              learn_rate=None, output_dir=None, seed=None):
        calls.append(Path(output_dir))
        time.sleep(delay)
        model.save(Path(output_dir), metadata={"epoch": 1})  # a checkpoint lands, like train() after epoch 1
        if fail:
            raise KeyboardInterrupt("killed mid-training")
        return model, {}
    return train


def test_start_model_cache_is_atomic_locked_and_checked(tiny_model, gold_items, tmp_path, monkeypatch):
    from ecommerce_ner import simulation as sim
    out = tmp_path / "start_seed0_n4"
    items = gold_items[:4]

    # Killed during training: nothing (in particular no ner_metadata.json) appears under out_dir.
    calls = []
    monkeypatch.setattr(EcommerceNERTrainer, "train", _fake_train(tiny_model, calls, fail=True))
    with pytest.raises(KeyboardInterrupt):
        sim.train_start_model(items, gold_items[4:], out, seed=0, epochs=3)
    assert calls and calls[0] != out
    assert not out.exists()
    assert not [p for p in tmp_path.iterdir() if ".tmp-" in p.name]

    # Concurrent workers: one trains, the other waits for the lock and loads the finished model.
    calls = []
    monkeypatch.setattr(EcommerceNERTrainer, "train", _fake_train(tiny_model, calls, delay=0.5))
    got = []
    threads = [threading.Thread(target=lambda: got.append(sim.train_start_model(items, gold_items[4:], out,
                                                                                 seed=0, epochs=3)))
               for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and len(got) == 2
    marker = json.loads((out / sim.START_MODEL_MARKER).read_text())
    assert marker["epochs"] == 3 and marker["n_items"] == 4

    # The cache key is (seed, n_seed) only: other training settings are refused, not silently reused.
    with pytest.raises(ValueError, match="epochs"):
        sim.train_start_model(items, gold_items[4:], out, seed=0, epochs=10)

    # Legacy caches (ner_metadata.json, no marker) still count as finished.
    legacy = tmp_path / "start_seed1_n4"
    tiny_model.save(legacy, metadata={"epoch": 3})
    monkeypatch.setattr(EcommerceNERTrainer, "train", lambda *a, **k: pytest.fail("legacy cache retrained"))
    assert sim.train_start_model(items, gold_items[4:], legacy, seed=1).nlp is not None


# --------------------------------------------------------------------------- 18 / 20: Neyman feedback, replay share


def test_observed_error_is_pooled_like_the_sampler_strata():
    from ecommerce_ner.simulation import observed_by_stratum
    cats = ["Big"] * 25 + ["Small"] * 5 + [""] * 3
    obs = {"Big": [True, False], "Small": [True, True], "Other": [False], "Gone": [True]}
    got = observed_by_stratum(obs, cats, min_stratum_size=20)
    assert set(got) == {"Big", "Other"}
    assert got["Big"] == 0.5
    assert got["Other"] == pytest.approx(3 / 4)  # Small (2 errors) + empty category + a category no longer in the pool


def test_neyman_run_feeds_pooled_strata_and_records_replay_share(records, gold_items, sim_cache, tmp_path,
                                                                 monkeypatch):
    from ecommerce_ner import al_strategies as al
    from ecommerce_ner.simulation import SimulationConfig, run_simulation
    seen = []

    class FakeNeyman:
        def __init__(self, model, observed_error=None, min_stratum_size=20, **kw):
            seen.append(dict(observed_error or {}))

        def sample(self, records, n, text_field="title", scores=None):
            return _random_pick(records, n, text_field)

    monkeypatch.setattr(al, "NeymanSampler", FakeNeyman)
    cfg = SimulationConfig(strategy="neyman", seed=0, n_seed=4, budget=2, n_rounds=2, start_epochs=1,
                           retrain_epochs=1, beam_width=2)
    assert cfg.replay_ratio == 0.8
    res = run_simulation(cfg, _sim_data(records, gold_items), sim_cache, None)
    # Every pool category has < 20 items, so the sampler's only stratum is "Other".
    assert seen[0] == {} and set(seen[1]) == {"Other"}
    # Round 1: 2 new labels, nominal 8 replay items capped by the 4 labelled before -> share 4/6.
    r1 = res["curve"][1]
    assert r1["replay_samples"] == 4 and r1["replay_share"] == pytest.approx(4 / 6, abs=1e-4)


def test_retrain_reports_realised_replay_share(tiny_model, gold_items, tmp_path):
    cfg = PipelineConfig(output_dir=tmp_path / "data", models_dir=tmp_path / "models",
                         latest_model_dir=tmp_path / "models/latest")
    base = tmp_path / "base"
    tiny_model.save(base)
    _, info = EcommerceNERTrainer(cfg).retrain(gold_items[:2], base_model_path=base, historical_data=gold_items[2:3],
                                               replay_ratio=0.8, n_epochs=1, seed=0)
    assert info["replay_ratio"] == 0.8 and info["replay_samples_nominal"] == 8
    assert info["replay_samples"] == 1 and info["replay_share"] == pytest.approx(1 / 3, abs=1e-4)


# --------------------------------------------------------------------------- 19: margin beam width


def test_margin_arm_uses_configured_beam_width(records, gold_items, sim_cache, monkeypatch):
    from ecommerce_ner import al_strategies as al
    from ecommerce_ner.simulation import SimulationConfig, run_simulation
    widths = []

    class FakeMargin:
        def __init__(self, model, beam_width=8):
            widths.append(beam_width)

        def sample(self, records, n_samples, text_field="title"):
            return _random_pick(records, n_samples, text_field)

    monkeypatch.setattr(al, "MarginSampler", FakeMargin)
    cfg = SimulationConfig(strategy="margin", seed=0, n_seed=4, budget=2, n_rounds=1, start_epochs=1,
                           retrain_epochs=1, beam_width=3)
    res = run_simulation(cfg, _sim_data(records, gold_items), sim_cache, None)
    assert widths == [3] and res["config"]["beam_width"] == 3


# --------------------------------------------------------------------------- 10: confidence of the emitted parse


def test_doubt_uses_greedy_action_confidence(tiny_model, records):
    from ecommerce_ner.uncertainty import greedy_action_probs, predict_with_confidence, score_texts
    texts = [r.title for r in records]
    nlp = tiny_model.nlp
    probs = greedy_action_probs(nlp, [nlp.make_doc(t) for t in texts])
    assert [len(p) for p in probs] == [len(nlp.make_doc(t)) for t in texts]  # one action per token
    assert all(0.0 < x <= 1.0 for p in probs for x in p)

    rows = predict_with_confidence(tiny_model, texts, beam_width=2, greedy_scores=True)
    ents = [e for _, es, _, _ in rows for e in es]
    assert ents and all(e["greedy_score"] > 0.0 for e in ents)
    for e in ents:  # a beam score of 0 is flagged as "not in the beam", not left as a real low marginal
        assert e["in_beam"] or e["score"] == 0.0

    greedy = score_texts(tiny_model, texts, beam_width=2)
    beam = score_texts(tiny_model, texts, beam_width=2, confidence="beam")
    for (_, es, _, _), g, b in zip(rows, greedy, beam):
        if es:
            assert g.mean_conf == pytest.approx(np.mean([e["greedy_score"] for e in es]), abs=1e-3)
            assert b.mean_conf == pytest.approx(np.mean([e["score"] for e in es]), abs=1e-3)
        assert g.n_not_in_beam == sum(not e["in_beam"] for e in es)
    # Beam width no longer decides the doubt: the emitted parse is scored the same way at any width.
    wide = score_texts(tiny_model, texts, beam_width=4)
    assert [f.mean_conf for f in wide] == [f.mean_conf for f in greedy]
    with pytest.raises(ValueError):
        score_texts(tiny_model, texts[:1], confidence="nope")


# --------------------------------------------------------------------------- 6 + 16: raw-gold metric


def _ruler_model(patterns):
    import spacy
    nlp = spacy.blank("en")
    nlp.add_pipe("entity_ruler", name="ner").add_patterns(patterns)
    return types.SimpleNamespace(nlp=nlp, config=None)


def test_evaluate_detailed_adds_raw_gold_metrics():
    from ecommerce_ner.evaluation import evaluate_detailed
    text = "Flower Case for iPhone 12/12 Pro"
    assert text[16:25] == "iPhone 12" and text[26:32] == "12 Pro"
    items = [{"parent_asin": "X1", "text": text, "category": "c",
              "entities": [[16, 25, "COMPATIBLE_DEVICE"], [26, 32, "COMPATIBLE_DEVICE"]]},
             {"parent_asin": "X2", "text": "Spigen Case", "category": "c", "entities": [[0, 6, "BRAND"]]}]
    # Predicts exactly the token-snapped gold: "iPhone" and "Pro" ("12/12" is one token), plus the brand.
    model = _ruler_model([{"label": "COMPATIBLE_DEVICE", "pattern": "iPhone"},
                          {"label": "COMPATIBLE_DEVICE", "pattern": "Pro"},
                          {"label": "BRAND", "pattern": "Spigen"}])
    m = evaluate_detailed(model, items, min_category_docs=1)
    assert (m["ents_p"], m["ents_r"], m["ents_f"]) == (1.0, 1.0, 1.0)  # primary metric unchanged: snapped gold
    assert m["raw_ents_p"] == pytest.approx(1 / 3, abs=1e-4) and m["raw_ents_r"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["n_gold_spans_raw"] == 3 and m["gold_snap_altered"] == 2
    assert m["gold_snap_altered_frac"] == pytest.approx(2 / 3, abs=1e-4)
    # Without token-internal boundaries both scores agree.
    m2 = evaluate_detailed(model, items[1:], min_category_docs=1)
    assert m2["raw_ents_f"] == m2["ents_f"] == 1.0 and m2["gold_snap_altered"] == 0


# --------------------------------------------------------------------------- 15 / 21 / 22: samplers


def test_uncertainty_cluster_kmeans_is_weighted_by_doubt(tiny_model):
    from ecommerce_ner.al_strategies import UncertaintyClusterSampler
    from ecommerce_ner.uncertainty import DoubtFeatures
    recs, scores = [], {}
    for i, (deg, doubt) in enumerate(((0, 0.9), (40, 0.05), (80, 0.04))):
        emb = np.zeros(768, np.float32)
        emb[0], emb[1] = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        recs.append(ProductRecord(parent_asin=f"W{i}", title=f"Spigen Case {i}", brand="", embedding=emb))
        scores[f"W{i}"] = DoubtFeatures(4, 1, 0.5, 0.5, 0.5, 0.5, 0.1, (), doubt)
    picked = UncertaintyClusterSampler(tiny_model, top_n=3, random_state=0).sample(recs, 1, scores=scores)
    # Unweighted, the single centroid is the mean direction (40 deg) -> W1; doubt-weighted it sits near W0.
    assert [c.parent_asin for c in picked] == ["W0"]


def test_ltr_state_keeps_constructor_settings_and_rng_streams(tiny_model, records, tmp_path):
    from ecommerce_ner.al_strategies import OnlineLTRSampler
    ltr = OnlineLTRSampler(tiny_model, surrogate="squared", slate_size=3, n_pca=2, radius=5.0, max_relevance=10.0,
                           practical_denominator=False, beam_width=2, mandatory_weight=0.3, random_state=7)
    cands = ltr.sample(records, 2)
    ltr.feedback({c.parent_asin: 1.0 for c in cands})
    restored = OnlineLTRSampler.load(ltr.save(tmp_path / "ltr.json"), tiny_model)
    assert (restored.radius, restored.max_relevance, restored.practical_denominator, restored.random_state) == \
        (5.0, 10.0, False, 7)
    assert (restored.scorer.beam_width, restored.scorer.mandatory_weight) == (2, 0.3)
    assert restored.ranker.radius == 5.0
    # RNG streams continue where they stopped instead of replaying from the seed on every load.
    assert restored.rng.random() == ltr.rng.random()
    assert restored.ranker.rng.random() == ltr.ranker.rng.random()


def test_hybrid_uses_random_state_and_rejects_full_text(records, tiny_model, monkeypatch):
    from ecommerce_ner import al_strategies as al
    from ecommerce_ner.embeddings import EmbeddingStore
    seen = []

    def fake_diversity(self, n_samples=50, random_state=42):
        seen.append(random_state)
        return self.records[:n_samples]

    monkeypatch.setattr(EmbeddingStore, "sample_diversity", fake_diversity)
    monkeypatch.setattr(EmbeddingStore, "calculate_uncertainty", lambda self, model, rec: (0.5, []))
    al.sample_candidates("hybrid", tiny_model, records, 2, random_state=123)
    al.sample_candidates("hybrid", tiny_model, records, 2)
    assert seen == [123, 42]
    with pytest.raises(ValueError, match="title"):
        al.sample_candidates("hybrid", tiny_model, records, 2, text_field="full")


# --------------------------------------------------------------------------- 14: Level-2 resume safety


def _l2_args(**over):
    import argparse
    a = dict(tuned=None, with_defaults=True, replay_ratios=[0.8], budgets=[50], seeds=[0], n_seed=100, rounds=8,
             retrain_epochs=8, start_epochs=15, recipe="incremental", swap_gate=False, pool_subsample=None,
             beam_width=4, code_version="abc")
    a.update(over)
    return argparse.Namespace(**a)


def test_level2_resume_checks_config_and_code_version(tmp_path, monkeypatch):
    import warnings
    arms = [l2.parse_arm("margin")]
    args = _l2_args()
    path = l2.run_path(tmp_path, "margin", 0.8, 50, 0)
    cfg = l2._cfg_dict(args, "margin", "margin", 0, 0.8, 50, {})
    path.write_text(json.dumps({"config": {**cfg, "n_rounds": 2}, "code_version": "abc"}))
    with pytest.raises(l2.ProtocolMismatch, match="n_rounds"):
        l2.build_jobs(arms, args, None, tmp_path)

    path.write_text(json.dumps({"config": cfg, "code_version": "abc"}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert l2.build_jobs(arms, args, None, tmp_path) == []
    path.write_text(json.dumps({"config": cfg, "code_version": "old"}))
    with pytest.warns(UserWarning, match="other code"):
        assert l2.build_jobs(arms, args, None, tmp_path) == []

    # The summary flags groups that mix code versions or configs.
    runs = [{"arm": "margin", "config": {**cfg, "seed": s}, "code_version": v} for s, v in ((0, "a"), (1, "b"))]
    assert any("code versions" in m for m in l2.mixed_groups(runs))
    runs[1]["code_version"] = "a"
    runs[1]["config"]["beam_width"] = 8
    assert any("different configs" in m for m in l2.mixed_groups(runs))

    # Every run JSON records the code version.
    from ecommerce_ner import simulation as sim
    monkeypatch.setattr(sim, "run_simulation", lambda cfg, data, cache, out: {
        "arm": cfg.arm, "config": {}, "curve": [], "final_test_f": 0.5, "auc_f": 0.4, "wall_time_s": 1.0})
    monkeypatch.setattr(sim.GoldData, "load", classmethod(lambda cls, *a, **k: None))
    out = tmp_path / "r.json"
    l2._run(cfg, str(tmp_path / "cache"), str(out))
    assert json.loads(out.read_text())["code_version"] == l2.code_fingerprint()


def test_level2_keeps_previous_protocol(tmp_path, monkeypatch):
    out = tmp_path / "l2"
    (out / "main").mkdir(parents=True)
    (out / "main" / "protocol.json").write_text(json.dumps({"rounds": 3, "arms": ["random"]}))
    l2.run_path(out / "main", "random", 0.8, 50, 0).write_text("{}")  # done -> no jobs
    monkeypatch.setattr(sys, "argv", ["level2_samplers.py", "--out-dir", str(out), "--arms", "random",
                                      "--seeds", "0", "--workers", "1"])
    l2.main()
    backups = list((out / "main").glob("protocol_*.json"))
    assert len(backups) == 1 and json.loads(backups[0].read_text())["rounds"] == 3
    assert json.loads((out / "main" / "protocol.json").read_text())["rounds"] == 8


# --------------------------------------------------------------------------- 17: synthetic reference corpus


def test_level3_synthetic_generator_dedupes_against_eval_sets(monkeypatch, tmp_path):
    from ecommerce_ner import closed_loop, judge, simulation, synthetic
    data = types.SimpleNamespace(pool=[{"text": "train title"}], dev=[{"text": "dev title"}],
                                 test=[{"text": "test title"}], test_strat=[{"text": "strat title"}])
    seen = {}

    class FakeGen:
        def __init__(self, client, *, reference_texts=(), seed=42, **kw):
            seen["ref"] = list(reference_texts)

    monkeypatch.setattr(simulation.GoldData, "load", classmethod(lambda cls, *a, **k: data))
    monkeypatch.setattr(synthetic, "SyntheticGenerator", FakeGen)
    monkeypatch.setattr(judge, "LLMJudge", lambda client: None)
    monkeypatch.setattr(l3, "_llm_client", lambda args: None)
    monkeypatch.setattr(closed_loop, "run_closed_loop",
                        lambda cfg, data, cache, **kw: {"final_test_f": 0.0, "auc_f": 0.0, "wall_time_s": 0.0})
    args = dict(gold_dir=None, cache_dir=str(tmp_path), n_seed=4, budget=2, rounds=1, replay_ratio=0.8,
                retrain_epochs=1, start_epochs=1, llm_base_url="http://x", ingest_batch=10, target_precision=0.9,
                synthetic_per_round=2, max_synthetic_share=0.2, calibrator="isotonic", gate_z=1.0,
                max_judge_per_round=None, requeue_deferred=False, judge_recall=0.7, judge_false_flag_rate=0.1,
                judge_missing_recall=0.5, a1_sampler="uncertainty")
    l3._run("A3", 0, args, str(tmp_path / "A3__seed0.json"))
    assert set(seen["ref"]) == {"train title", "dev title", "test title", "strat title"}


# --------------------------------------------------------------------------- 13: report tables


def _report_run(arm, seed, f, labels=(100, 150, 200), rr=0.8, budget=50, raw=None):
    pl = {lab: {"f": f} for lab in ("BRAND", "PRODUCT_TYPE", "COLOR_ATTR")}
    curve = []
    for x in labels:
        test = {"ents_f": f, "macro_f": f, "category_f_std": 0.1, "demand_weighted_f": f, "per_label": pl}
        if raw is not None:
            test["raw_ents_f"] = raw
        curve.append({"labels": x, "test": test})
    return {"arm": arm, "config": {"seed": seed, "replay_ratio": rr, "budget": budget}, "curve": curve,
            "final_test_f": f, "auc_f": f, "final_macro_f": f, "final_category_f_std": 0.1, "wall_time_s": 1.0}


def _table_rows_aligned(lines):
    """Every Markdown table row has as many cells as its header."""
    i = 0
    while i < len(lines):
        if lines[i].startswith("| ") and i + 1 < len(lines) and lines[i + 1].startswith("|---"):
            n = lines[i].count(" |")
            assert lines[i + 1].count("---|") == n, lines[i]
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                assert lines[j].count(" |") == n, (lines[i], lines[j])
                j += 1
            i = j
        else:
            i += 1


def test_report_tables_do_not_put_pipes_in_cells(tmp_path):
    runs = [_report_run("random", s, 0.70, raw=0.65) for s in range(3)] + \
           [_report_run("margin", s, 0.72) for s in range(3)] + \
           [_report_run("random", s, 0.60, rr=0.25) for s in range(3)] + \
           [_report_run("upper-bound", s, 0.84, labels=(6195,)) for s in range(3)]
    d = tmp_path / "runs"
    d.mkdir()
    for i, r in enumerate(runs):
        (d / f"{i}.json").write_text(json.dumps(r))
    lines = make_report.runs_section("## T", d, "random", "intro")
    _table_rows_aligned(lines)
    assert not any("| rr=" in l for l in lines)
    per_label = lines.index(next(l for l in lines if l.startswith("| Arm | BRAND")))
    assert lines[per_label + 2].startswith("| margin (rr=0.8, B=50) | 0.720 |")
    # One learning-curve table per (rr, B) group with that group's own grid; a run on another grid (the
    # single-point upper bound) is listed below the table instead of under the first label column.
    curve_heads = [l for l in lines if l.startswith("**Learning curves")]
    assert len(curve_heads) == 2
    i = lines.index(next(l for l in curve_heads if "= 0.8," in l))
    assert lines[i + 2] == "| Arm | 100 | 150 | 200 |"
    assert not any(l.startswith("| upper-bound | 0.840") for l in lines)
    assert "Other label grid — upper-bound: 0.840 at 6195 labels" in lines
    # Optional raw-gold column: only in the group whose runs carry raw_ents_f.
    heads = [l for l in lines if l.startswith("| Arm | Seeds")]
    assert sum("Final F1 (raw gold)" in h for h in heads) == 1
    row = next(l for l in lines if l.startswith("| random | 3 |") and "0.6500" in l)
    assert row.count(" |") == next(h for h in heads if "raw gold" in h).count(" |")
