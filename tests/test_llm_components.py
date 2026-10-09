"""Tests for the LLM / KG components: llm_client, judge, synthetic, kg, curation.

Everything runs offline against MockLLMClient or a fake transport.
"""

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from ecommerce_ner.curation import assert_no_synthetic, clean_spans, curate_training_set, is_synthetic
from ecommerce_ner.judge import (
    CORRECT, NOT_ENTITY, UNJUDGED, WRONG_BOUNDARY, WRONG_LABEL, JudgeInput, JudgeResult, LLMJudge,
    judge_error_detection_metrics,
)
from ecommerce_ner.kg import KGNormalizer, KnowledgeGraph, audit_precision, extract_triples, wilson_interval
from ecommerce_ner.llm_client import (
    LLMError, MockLLMClient, OpenAICompatibleClient, _RetryableHTTPError, chat_completions_url,
    parse_json_content,
)
from ecommerce_ner.llm_guidelines import LABELS, align_mentions, label_definitions, normalize_label
from ecommerce_ner.synthetic import (
    NearDuplicateIndex, SyntheticGenerator, jaccard, normalize_text, rare_labels, validate_synthetic_item,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "llm_gold"


def _span(text, sub, label, occurrence=0, score=None):
    i = -1
    for _ in range(occurrence + 1):
        i = text.index(sub, i + 1)
    d = {"text": sub, "label": label, "start_char": i, "end_char": i + len(sub)}
    if score is not None:
        d["score"] = score
    return d


def _tuple(text, sub, label, occurrence=0):
    d = _span(text, sub, label, occurrence)
    return [d["start_char"], d["end_char"], label]


# --------------------------------------------------------------------------- llm_client


def _ok_response(content, prompt_tokens=100, completion_tokens=20):
    return {"model": "srv-model", "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}}


def test_openai_client_body_retries_and_usage(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    calls = []
    script = [
        _RetryableHTTPError(503, "busy"),
        _ok_response("not json at all"),                    # unparsable content -> retried
        _ok_response('<think>hmm</think>```json\n{"e": [1]}\n```', 1000, 500),
    ]

    def transport(url, body, headers, timeout):
        calls.append((url, json.loads(body), headers))
        step = script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    sleeps = []
    client = OpenAICompatibleClient("http://h:1/v1", "m1", api_key_env="TEST_LLM_KEY", retries=3,
                                    price_prompt_per_1k=0.5, price_completion_per_1k=2.0,
                                    transport=transport, sleep=sleeps.append, extra_body={"seed": 7})
    schema = {"type": "object"}
    resp = client.complete_json([{"role": "user", "content": "hi"}], schema, max_tokens=64)
    assert resp.data == {"e": [1]} and resp.attempts == 3 and resp.model == "srv-model"
    url, body, headers = calls[0]
    assert url == "http://h:1/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test"
    assert body["response_format"]["json_schema"]["schema"] == schema
    assert body["cache_prompt"] is True and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["seed"] == 7 and body["max_tokens"] == 64 and body["temperature"] == 0.0
    assert len(sleeps) == 2
    u = client.usage.to_dict()
    assert u["prompt_tokens"] == 1100 and u["completion_tokens"] == 520
    assert u["requests"] == 3 and u["retries"] == 2 and u["failed_requests"] == 0
    assert u["cost_usd"] == pytest.approx(1100 * 0.5 / 1000 + 520 * 2.0 / 1000)


def test_openai_client_gives_up_and_hosted_mode():
    def transport(url, body, headers, timeout):
        raise _RetryableHTTPError(429, "slow down", retry_after=0)

    client = OpenAICompatibleClient("https://api.example.com", "gpt", api_key="k", retries=1, llama_cpp=False,
                                    response_format="json_object", transport=transport, sleep=lambda s: None)
    body = client.build_body([{"role": "user", "content": "x"}], {"type": "object"}, 10, None, "r")
    assert "cache_prompt" not in body and body["response_format"] == {"type": "json_object"}
    with pytest.raises(LLMError):
        client.chat_json([{"role": "user", "content": "x"}])
    assert client.usage.failed_requests == 1 and client.usage.retries == 1

    def fatal(url, body, headers, timeout):
        raise LLMError("HTTP 401")

    c2 = OpenAICompatibleClient(transport=fatal, retries=5, sleep=lambda s: None)
    with pytest.raises(LLMError):
        c2.chat_json([{"role": "user", "content": "x"}])
    assert c2.usage.retries == 0


def test_url_and_json_helpers_and_mock_usage():
    assert chat_completions_url("http://x:8090") == "http://x:8090/v1/chat/completions"
    assert chat_completions_url("http://x/v1/") == "http://x/v1/chat/completions"
    assert chat_completions_url("http://x/v1/chat/completions") == "http://x/v1/chat/completions"
    assert parse_json_content('Sure! {"a": 1} hope this helps') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json_content("[1, 2]")
    mock = MockLLMClient(lambda m, s: {"ok": True}, price_prompt_per_1k=1.0)
    assert mock.chat_json([{"role": "user", "content": "x" * 400}]) == {"ok": True}
    assert mock.usage.prompt_tokens == 100 and mock.usage.requests == 1 and mock.usage.cost_usd > 0
    boom = MockLLMClient(lambda m, s: 1 / 0)
    with pytest.raises(LLMError):
        boom.chat_json([])


# --------------------------------------------------------------------------- guidelines


def test_guidelines_shared_with_gold_annotator():
    defs = label_definitions()
    for lab in LABELS:
        assert lab in defs
    assert "Answer with JSON only" not in defs and "expert annotator" not in defs
    assert normalize_label("type") == "PRODUCT_TYPE" and normalize_label("COLOR_ATTR") == "COLOR_ATTR"
    assert normalize_label("device") == "COMPATIBLE_DEVICE" and normalize_label("junk") is None


def test_align_mentions_port_matches_gold_data():
    spec = importlib.util.spec_from_file_location("gold_data_for_parity", SCRIPTS / "gold_data.py")
    gd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gd)
    cases = [
        ("Spigen Case - Black/Black/Stealth",
         [("Spigen", "BRAND"), ("Case", "PRODUCT_TYPE"), ("Black", "COLOR_ATTR"), ("Black", "COLOR_ATTR"),
          ("Stealth", "COLOR_ATTR")]),
        ("Clear Case for iPhone 14 by ESR",
         [("ESR", "BRAND"), ("iphone 14", "COMPATIBLE_DEVICE"), (" Clear,", "COLOR_ATTR"),
          ("Pixel 8", "COMPATIBLE_DEVICE")]),
        ("Case Case", [("Case", "PRODUCT_TYPE")] * 3),
    ]
    for text, ments in cases:
        m = [{"text": t, "label": l} for t, l in ments]
        assert align_mentions(text, m) == gd.align_mentions(text, m)
    spans, un = align_mentions("Case Case", [{"text": "Case", "label": "PRODUCT_TYPE"}], occupied=[(0, 4)])
    assert spans == [(5, 9, "PRODUCT_TYPE")] and not un


# --------------------------------------------------------------------------- judge

T1 = "Spigen Tough Armor Case for iPhone 14 Pro, Slim Black"
T2 = "Anker Power Bank Black"
T3 = "ESR Screen Protector"

PRED1 = [_span(T1, "Spigen", "BRAND", score=0.95), _span(T1, "Tough Armor", "BRAND", score=0.4),
         _span(T1, "Case", "PRODUCT_TYPE", score=0.9), _span(T1, "iPhone 14", "COMPATIBLE_DEVICE", score=0.5),
         _span(T1, "Black", "MATERIAL", score=0.3)]
GOLD1 = [_tuple(T1, "Spigen", "BRAND"), _tuple(T1, "Case", "PRODUCT_TYPE"),
         _tuple(T1, "iPhone 14 Pro", "COMPATIBLE_DEVICE"), _tuple(T1, "Slim", "COLOR_ATTR"),
         _tuple(T1, "Black", "COLOR_ATTR")]
PRED2 = [_span(T2, "Anker", "BRAND"), _span(T2, "Power Bank", "PRODUCT_TYPE"), _span(T2, "Black", "MATERIAL")]
GOLD2 = [_tuple(T2, "Anker", "BRAND"), _tuple(T2, "Power Bank", "PRODUCT_TYPE"), _tuple(T2, "Black", "COLOR_ATTR")]
PRED3 = [_span(T3, "ESR", "BRAND"), _span(T3, "Screen Protector", "PRODUCT_TYPE")]
GOLD3 = [_tuple(T3, "ESR", "BRAND"), _tuple(T3, "Screen Protector", "PRODUCT_TYPE")]

ANSWERS = {
    T1: {"v": [{"i": 0, "v": "correct", "r": "brand"},
               {"i": 1, "v": "not_entity", "r": "product line"},
               {"i": 2, "v": "correct"},
               {"i": 3, "v": "wrong_boundary", "t": "iPhone 14 Pro"},
               {"i": 4, "v": "wrong_label", "l": "ATTR"}],
         "m": [{"t": "Slim", "l": "ATTR"}, {"t": "Pixel 8", "l": "DEVICE"}]},
    T2: {"v": [{"i": 0, "v": "not_entity"}, {"i": 1, "v": "correct"}, {"i": 2, "v": "correct"}], "m": []},
    T3: {"v": [{"i": 0, "v": "correct"}, {"i": 1, "v": "correct"}], "m": []},
}


def _judge_responder(messages, schema):
    title = re.search(r"^Title: (.*)$", messages[-1]["content"], re.M).group(1)
    return ANSWERS[title]


def test_judge_prompt_parsing_and_alignment():
    client = MockLLMClient(_judge_responder)
    judge = LLMJudge(client)
    msgs = judge.build_messages(T1, PRED1, brand_hint="Spigen", category="Cell Phones & Accessories",
                                context="Military grade drop protection")
    assert msgs[0]["role"] == "system" and "COMPATIBLE_DEVICE" in msgs[0]["content"]
    assert len(msgs) == 1 + 2 * 4 + 1  # system + 4 demos + request
    last = msgs[-1]["content"]
    assert '1. "Tough Armor" -> BRAND' in last and "Seller brand (metadata): Spigen" in last
    assert "Military grade drop protection" in last
    for m in msgs[1:-1:2]:  # the demonstrations' candidates are valid and aligned
        assert "Candidates:" in m["content"]

    res = judge.judge(T1, PRED1, brand_hint="Spigen", parent_asin="A1")
    assert [v.verdict for v in res.verdicts] == [CORRECT, NOT_ENTITY, CORRECT, WRONG_BOUNDARY, WRONG_LABEL]
    dev = res.verdicts[3]
    assert (dev.suggested_start, dev.suggested_end) == (28, 41) and T1[28:41] == "iPhone 14 Pro"
    assert dev.suggested_label == "COMPATIBLE_DEVICE" and dev.score == 0.5
    assert res.verdicts[4].suggested_label == "COLOR_ATTR"
    assert [(m.text, m.label) for m in res.missing] == [("Slim", "COLOR_ATTR")]
    assert res.unaligned_missing == [{"text": "Pixel 8", "label": "COMPATIBLE_DEVICE"}]
    assert not res.agrees and len(res.flagged) == 3
    assert res.corrected_entities() == sorted(GOLD1)
    assert res.prompt_tokens > 0 and res.model == "mock-llm"
    rt = JudgeResult.from_dict(json.loads(json.dumps(res.to_dict())))
    assert rt.corrected_entities() == res.corrected_entities() and rt.agrees == res.agrees


def test_judge_normalises_noop_and_bad_outputs_and_failures():
    text = "Spigen Case Black"
    preds = [_span(text, "Spigen", "BRAND"), _span(text, "Case", "PRODUCT_TYPE"), _span(text, "Black", "COLOR_ATTR")]
    judge = LLMJudge(MockLLMClient(lambda m, s: {
        "v": [{"i": 0, "v": "wrong_label", "l": "BRAND"},        # no-op -> correct
              {"i": 1, "v": "wrong_boundary", "t": "Case"},       # same text -> correct
              {"i": 7, "v": "correct"}],                          # bad index; candidate 2 unjudged
        "m": [{"t": "Case", "l": "TYPE"}]}))                      # overlaps a kept span -> unaligned
    res = judge.judge(text, preds)
    assert [v.verdict for v in res.verdicts] == [CORRECT, CORRECT, UNJUDGED]
    assert not res.agrees and res.n_unjudged == 1 and not res.missing and res.unaligned_missing
    assert res.corrected_entities() == [[s, e, l] for s, e, l in sorted(
        (p["start_char"], p["end_char"], p["label"]) for p in preds)]

    failing = LLMJudge(MockLLMClient(lambda m, s: "definitely not json"))
    res = failing.judge(text, preds)
    assert res.error and not res.ok and not res.agrees and res.n_unjudged == 3

    empty = LLMJudge(MockLLMClient(lambda m, s: {"v": [], "m": []})).judge("Just words here", [])
    assert empty.agrees and empty.corrected_entities() == []


def test_judge_batch_order_and_leakage_guard():
    judge = LLMJudge(MockLLMClient(_judge_responder), few_shot=False, include_rationale=False)
    items = [JudgeInput(T1, PRED1, "Spigen"), {"text": T2, "predictions": PRED2}, JudgeInput(T3, PRED3)]
    results = judge.judge_batch(items, max_workers=3)
    assert [r.text for r in results] == [T1, T2, T3]
    assert results[2].agrees and not results[1].agrees
    assert '"r"' not in judge.system_prompt
    with pytest.raises(ValueError, match="gold"):
        judge.judge_batch([{"text": T3, "entities": GOLD3}])
    ji = JudgeInput.from_record({"parent_asin": "B1", "title": T3, "brand": "ESR", "main_category": "\\N",
                                 "features_text": "Tempered glass", "entities": GOLD3}, PRED3)
    assert ji.predictions == PRED3 and ji.context == "Tempered glass" and ji.parent_asin == "B1"


def test_judge_error_detection_metrics_hand_checked():
    judge = LLMJudge(MockLLMClient(_judge_responder))
    r1, r2 = judge.judge(T1, PRED1), judge.judge(T2, PRED2)
    m = judge_error_detection_metrics([PRED1, PRED2, PRED3], [r1, r2, None], [GOLD1, GOLD2, GOLD3])
    # r1: Spigen TN, Tough Armor TP, Case TN, iPhone 14 TP, Black/MATERIAL TP; r2: Anker FP, Power Bank TN, Black FN
    d = m["detection"]
    assert (d["tp"], d["fp"], d["fn"], d["tn"]) == (3, 1, 1, 3)
    assert d["precision"] == 0.75 and d["recall"] == 0.75
    assert m["approved_error_rate"] == 0.25 and m["fix_accuracy"] == 1.0
    assert m["n_judged_records"] == 2 and m["n_spans_judged"] == 8
    assert m["by_error_type"]["spurious"]["errors"] == 1 and m["by_error_type"]["label"]["errors"] == 2
    assert m["by_error_type"]["boundary"] == {"errors": 1, "caught": 1, "recall": 1.0}
    assert m["missing"] == {"ner_missed_gold_spans": 4, "judge_suggested": 1, "tp": 1, "precision": 1.0,
                            "recall": 0.25}
    assert m["record_level"]["tp"] == 2 and m["record_level"]["fp"] == 0
    assert (m["ner"]["tp"], m["ner"]["fp"], m["ner"]["fn"]) == (6, 4, 4)
    assert (m["after_judge"]["tp"], m["after_judge"]["fp"], m["after_judge"]["fn"]) == (8, 1, 2)
    with pytest.raises(ValueError):
        judge_error_detection_metrics([PRED1], [], [GOLD1])


# --------------------------------------------------------------------------- synthetic

EXAMPLES = [
    {"parent_asin": "R1", "text": "Otterbox Defender Case for iPhone 13, Black", "brand_hint": "OtterBox",
     "category": "Cell Phones & Accessories",
     "entities": [[0, 8, "BRAND"], [18, 22, "PRODUCT_TYPE"], [27, 36, "COMPATIBLE_DEVICE"], [38, 43, "COLOR_ATTR"]]},
    {"parent_asin": "R2", "text": "Leather Wallet Case for Galaxy S22", "brand_hint": "\\N", "category": "",
     "entities": [[0, 7, "MATERIAL"], [8, 19, "PRODUCT_TYPE"], [24, 34, "COMPATIBLE_DEVICE"]]},
]
REFERENCE = ["Spigen Liquid Air Armor TPU Case for Pixel 8 Matte Black", EXAMPLES[0]["text"], EXAMPLES[1]["text"]]

GOOD = {"title": "Caseology Nano Pop Silicone Case for iPhone 15 Pro, Carbon Fiber Texture",
        "brand": "Caseology", "category": "Cell Phones & Accessories",
        "e": [{"t": "Caseology", "l": "BRAND"}, {"t": "Silicone", "l": "MATERIAL"}, {"t": "Case", "l": "TYPE"},
              {"t": "iPhone 15 Pro", "l": "DEVICE"}, {"t": "Carbon Fiber", "l": "MATERIAL"}]}
SYNTH_RAW = [
    GOOD,
    dict(GOOD, title="Caseology Nano Pop Silicone Case for iPhone 15 Pro - Carbon Fiber Texture"),  # batch dup
    {"title": "Spigen Liquid Air Armor TPU Case for Pixel 8, Matte Black", "brand": "Spigen",               # ref dup
     "e": [{"t": "Spigen", "l": "BRAND"}, {"t": "TPU", "l": "MATERIAL"}, {"t": "Case", "l": "TYPE"}]},
    {"title": "Totallee Thin Case for iPhone 14 in Frosted Clear", "e": [{"t": "Totallee", "l": "BRAND"},
                                                                          {"t": "Case", "l": "TYPE"}]},     # no target
    {"title": "ESR Aluminum Stand for iPad Pro 12.9", "e": [{"t": "ESR", "l": "BRAND"},
                                                             {"t": "aluminum", "l": "MATERIAL"}]},          # case mismatch
    {"title": "Moft Vegan Leather Laptop Sleeve 14 inch Charcoal Gray",
     "e": [{"t": "Moft", "l": "BRAND"}, {"t": "Vegan Leather", "l": "MATERIAL"},
           {"t": "Laptop Sleeve", "l": "TYPE"}, {"t": "Charcoal Gray", "l": "ATTR"}]},
]


def test_validate_synthetic_item_reasons():
    ok, why = validate_synthetic_item(GOOD["title"], GOOD["e"], target_labels=["MATERIAL"])
    assert why is None and ("Carbon Fiber" in [GOOD["title"][s:e] for s, e, _ in ok])
    assert validate_synthetic_item("short", [], min_len=15)[1] == "too_short"
    assert validate_synthetic_item(" padded title here ok", [])[1] == "untrimmed_whitespace"
    assert validate_synthetic_item("Anker Power Bank Portable", [{"t": "Anker", "l": "NOPE"}])[1] == "bad_label"
    assert validate_synthetic_item("Anker Power Bank Portable", [{"t": "anker", "l": "BRAND"}])[1] == \
        "unaligned_mention"
    assert validate_synthetic_item("Anker Power Bank Portable", [{"t": "Anker", "l": "BRAND"}],
                                   target_labels=["MATERIAL"])[1] == "missing_target_label"
    assert validate_synthetic_item("Anker Power Bank Portable", [{"t": "Anker", "l": "BRAND"}] * 2)[1] == \
        "unaligned_mention"  # second copy has nowhere to go (no overlaps allowed)


def test_synthetic_generation_validation_dedupe_provenance():
    client = MockLLMClient(lambda m, s: {"items": SYNTH_RAW}, model="gen-model")
    gen = SyntheticGenerator(client, reference_texts=REFERENCE, near_dup_threshold=0.8, items_per_request=6,
                             n_examples=2, seed=1)
    batch = gen.generate(["MATERIAL"], n_items=5, examples=EXAMPLES, max_requests=1)
    assert [it["text"] for it in batch.items] == [SYNTH_RAW[0]["title"], SYNTH_RAW[5]["title"]]
    assert batch.stats["rejected"] == {"duplicate_in_batch": 1, "duplicate_of_reference": 1,
                                       "missing_target_label": 1, "unaligned_mention": 1}
    assert batch.stats["requests"] == 1 and batch.usage["requests"] == 1 and batch.usage["prompt_tokens"] > 0
    it = batch.items[0]
    assert it["source"] == "synthetic" and it["action"] == "synthetic" and it["parent_asin"].startswith("SYN-")
    assert [it["text"][s:e] for s, e, _ in it["entities"]] == [
        "Caseology", "Silicone", "Case", "iPhone 15 Pro", "Carbon Fiber"]
    prov = it["provenance"]
    assert prov["generator_model"] == "gen-model" and prov["target_labels"] == ["MATERIAL"]
    assert len(prov["prompt_hash"]) == 16 and prov["created_at"].endswith("+00:00")
    assert prov["judge_verified"] is None and set(prov["seed_example_asins"]) == {"R1", "R2"}
    user = client.calls[0]["messages"][-1]["content"]
    assert "TARGET labels: MATERIAL (=MATERIAL)" in user and "Otterbox Defender Case" in user
    assert client.calls[0]["schema"]["required"] == ["items"]


def test_synthetic_judge_validation_modes():
    def judge_responder(messages, schema):
        title = re.search(r"^Title: (.*)$", messages[-1]["content"], re.M).group(1)
        n = len(re.findall(r"^\d+\. ", messages[-1]["content"], re.M))
        if title.startswith("Moft"):  # dispute "Charcoal Gray" -> not_entity
            return {"v": [{"i": i, "v": "not_entity" if i == 3 else "correct"} for i in range(n)], "m": []}
        return {"v": [{"i": i, "v": "correct"} for i in range(n)], "m": []}

    judge = LLMJudge(MockLLMClient(judge_responder), few_shot=False)
    raw = [SYNTH_RAW[0], SYNTH_RAW[5]]
    gen = SyntheticGenerator(MockLLMClient(lambda m, s: {"items": raw}), judge=judge)
    batch = gen.generate(["MATERIAL"], n_items=2, examples=EXAMPLES, max_requests=1)
    assert len(batch.items) == 1 and batch.items[0]["provenance"]["judge_verified"] is True
    assert batch.stats["rejected"] == {"judge_rejected": 1}

    gen = SyntheticGenerator(MockLLMClient(lambda m, s: {"items": raw}), judge=judge, judge_mode="correct")
    batch = gen.generate(["MATERIAL"], n_items=2, examples=EXAMPLES, max_requests=1)
    moft = batch.items[1]
    assert moft["provenance"]["judge_verified"] is False and moft["provenance"]["judge_corrected"]
    assert "COLOR_ATTR" not in {e[2] for e in moft["entities"]}


def test_near_duplicate_index_and_rare_labels():
    a, b = "Spigen Case for iPhone 14 Black", "SPIGEN case for iPhone-14 (Black)"
    assert normalize_text(a) == normalize_text(b)
    idx = NearDuplicateIndex(["Totally different phone holder", a])
    assert idx.max_similarity(b) == (1.0, a)
    c = "Spigen Case for iPhone 14 Blue"
    sim, match = idx.max_similarity(c)
    assert match == a and sim == pytest.approx(jaccard(a, c), abs=1e-9) and 0.5 < sim < 1.0
    assert NearDuplicateIndex().max_similarity("x") == (0.0, None)
    assert rare_labels(EXAMPLES, k=2) == ["BRAND", "MATERIAL"]  # ties broken by label order


# --------------------------------------------------------------------------- kg


def test_kg_normalisation_elliptical_devices_and_brands():
    n = KGNormalizer()
    assert n.normalize_devices(["iPhone 14", "14 Pro", "13", "Galaxy S22", "S21", "iPhone 12/12 Pro", "Pro Max"]) == [
        ["iPhone 14"], ["iPhone 14 Pro"], ["iPhone 13"], ["Galaxy S22"], ["Galaxy S21"],
        ["iPhone 12", "iPhone 12 Pro"], ["iPhone 12 Pro Max"]]
    assert n.normalize_devices(["Apple Watch", "Series 8", "7", "SE"]) == [
        ["Apple Watch"], ["Apple Watch Series 8"], ["Apple Watch Series 7"], ["Apple Watch SE"]]
    assert n.normalize_device("Apple iPhone Xs Max") == "iPhone XS Max"
    assert n.normalize_device("samsung galaxy s23 ultra") == "Galaxy S23 Ultra"
    assert n.normalize_brand("UA", "Under Armour") == "Under Armour"
    assert n.normalize_brand("DeBin", "De-Bin") == "De-Bin"
    n.learn_brands(["OtterBox", "OtterBox", "Otterbox", "\\N"])
    assert n.normalize_brand("OTTERBOX") == "OtterBox" and n.normalize_brand("spigen") == "Spigen"
    assert n.normalize_material("PC") == n.normalize_material("Hard PC") == "Polycarbonate"
    assert n.normalize_material("Soft TPU") == "TPU" and n.normalize_material("aluminium") == "Aluminum"
    assert n.normalize_product_type("Screen Protectors") == "Screen Protector"
    assert n.normalize_product_type("Glass") == "Glass"
    assert n.normalize_attribute("Ultra-Thin") == n.normalize_attribute("ultra thin") == "Ultra Thin"
    assert n.normalize_attribute("grey") == "Gray"


REC = {"parent_asin": "B01", "text": "UA Protect Case for iPhone 14, 14 Pro | Hard PC Case - Black/black",
       "brand_hint": "Under Armour", "category": "Cell Phones & Accessories"}


def _rec_entities():
    t = REC["text"]
    return [dict(_span(t, "UA", "BRAND"), score=0.9), dict(_span(t, "Case", "PRODUCT_TYPE"), score=0.95),
            dict(_span(t, "iPhone 14", "COMPATIBLE_DEVICE"), score=0.8),
            dict(_span(t, "14 Pro", "COMPATIBLE_DEVICE"), score=0.6, route="judge", judge_verified=True),
            dict(_span(t, "Hard PC", "MATERIAL"), score=0.7), dict(_span(t, "Case", "PRODUCT_TYPE", 1), score=0.85),
            dict(_span(t, "Black", "COLOR_ATTR"), score=0.9), dict(_span(t, "black", "COLOR_ATTR"), score=0.5),
            {"start_char": 0, "end_char": 999, "label": "BRAND"}]  # out of bounds -> ignored


def test_kg_triples_dedupe_and_provenance():
    triples = extract_triples(REC, _rec_entities(), model_version="ner_v1")
    assert len(triples) == 8
    dev = [t for t in triples if t.predicate == "compatibleWith"]
    assert [t.object for t in dev] == ["iPhone 14", "iPhone 14 Pro"]
    assert dev[1].route == "judge" and dev[1].judge_verified and dev[1].surface == "14 Pro"
    assert triples[0].object == "Under Armour" and triples[0].object_id == "Brand:underarmour"

    kg = KnowledgeGraph()
    kg.add_record(REC, _rec_entities(), model_version="ner_v1")
    kg.add_record({"parent_asin": "B02", "text": "Under Armour Case", "brand_hint": "Under Armour"},
                  [[0, 12, "BRAND"], [13, 17, "PRODUCT_TYPE"]], route="human")
    st = kg.stats()
    assert st["products"] == 2 and st["mentions"] == 10 and st["edges"] == 8
    case = kg.edges[("product:B01", "isA", "ProductType:case")]
    assert case.support == 2 and case.confidence == 0.95 and case.mean_confidence == pytest.approx(0.9)
    black = kg.edges[("product:B01", "hasAttribute", "Attribute:black")]
    assert black.support == 2 and len(black.evidence) == 2
    assert kg.edges[("product:B01", "compatibleWith", "Device:iphone 14 pro")].route == "judge"
    assert kg.entity_support("Brand:underarmour") == 2
    assert sorted(kg.entities["Brand:underarmour"]["aliases"]) == ["UA", "Under Armour"]
    assert kg.objects_of("B01", "madeOf") == ["Polycarbonate"]
    assert kg.edges[("product:B02", "hasBrand", "Brand:underarmour")].route == "human"


def test_kg_exports_and_audit(tmp_path):
    kg = KnowledgeGraph()
    kg.add_record(REC, _rec_entities(), model_version="ner_v1")
    path = kg.to_jsonl(tmp_path / "kg" / "triples.jsonl")
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert len(lines) == len(kg) and all({"subject", "predicate", "object", "evidence"} <= set(l) for l in lines)
    assert lines[0]["subject_title"] == REC["text"]
    kg2 = KnowledgeGraph.from_jsonl(path)
    assert kg2.stats() == kg.stats()

    out = kg.to_neo4j_csv(tmp_path / "neo4j")
    with open(out["relationships"], newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0][:3] == [":START_ID", ":END_ID", ":TYPE"] and len(rows) == len(kg) + 1
    assert {r[2] for r in rows[1:]} == {"HAS_BRAND", "IS_A", "COMPATIBLE_WITH", "MADE_OF", "HAS_ATTRIBUTE"}
    with open(out["entities"], newline="") as f:
        ents = list(csv.DictReader(f))
    ids = {e["id:ID"] for e in ents}
    with open(out["products"], newline="") as f:
        ids |= {p["id:ID"] for p in csv.DictReader(f)}
    assert all(r[0] in ids and r[1] in ids for r in rows[1:])  # no dangling relationship ends
    assert "neo4j-admin database import full" in out["import_command"]

    s1 = kg.sample_for_audit(3, seed=5)
    assert s1 == kg.sample_for_audit(3, seed=5) and len(s1) == 3
    assert all(r["audit"] == {"correct": None, "notes": ""} and r["title"] == REC["text"] for r in s1)
    judged = kg.sample_for_audit(10, where={"routes": "judge"})
    assert [r["object"] for r in judged] == ["iPhone 14 Pro"]
    assert len(kg.sample_for_audit(10, where={"predicate": ["isA", "madeOf"]})) == 2
    assert len(kg.sample_for_audit(10, where=lambda r: r["confidence"] >= 0.9)) == 3
    if importlib.util.find_spec("networkx") is None:
        with pytest.raises(ImportError):
            kg.to_networkx()


def test_audit_precision_wilson():
    lo, hi = wilson_interval(8, 10)
    from scipy.stats import binomtest
    ci = binomtest(8, 10).proportion_ci(confidence_level=0.95, method="wilson")
    assert lo == pytest.approx(ci.low, abs=1e-3) and hi == pytest.approx(ci.high, abs=1e-3)
    rows = [{"audit": {"correct": True}}] * 8 + [{"audit": {"correct": False}}] * 2 + [{"audit": {"correct": None}}]
    est = audit_precision(rows)
    assert (est.n, est.n_correct, est.n_unaudited) == (10, 8, 1) and est.precision == 0.8
    assert est.ci_low == pytest.approx(lo) and est.confidence_level == pytest.approx(0.95, abs=1e-3)
    assert audit_precision([True, True]).ci_high == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


# --------------------------------------------------------------------------- curation


def _item(text, ents, **kw):
    return dict({"parent_asin": kw.pop("asin", text[:6]), "text": text, "entities": ents}, **kw)


def test_clean_spans():
    spans, drops = clean_spans("Anker Power Bank", [[0, 5, "BRAND"], [0, 11, "BRAND"], [6, 16, "PRODUCT_TYPE"],
                                                    [5, 5, "BRAND"], [0, 99, "BRAND"], [6, 11, "NOPE"],
                                                    [5, 11, "PRODUCT_TYPE"]])
    assert spans == [(0, 11, "BRAND")] or spans == [(0, 5, "BRAND"), (6, 16, "PRODUCT_TYPE")]
    assert drops["bad_label"] == 1 and drops["out_of_bounds"] == 2 and drops["overlap"] >= 1
    trimmed, _ = clean_spans("Anker Power Bank", [[5, 11, "PRODUCT_TYPE"]])
    assert trimmed == [(6, 11, "PRODUCT_TYPE")]


def test_curation_dedupe_cap_provenance_and_leakage():
    human = [
        _item("Spigen Case for iPhone 14", [[0, 6, "BRAND"], [7, 11, "PRODUCT_TYPE"]], timestamp=1, asin="H1"),
        _item("Spigen Case for iPhone 14", [[0, 6, "BRAND"]], timestamp=5, asin="H1"),   # newer wins
        _item("Anker Power Bank", [[0, 5, "BRAND"], [6, 16, "PRODUCT_TYPE"], [0, 3, "NOPE"]], asin="H2"),
        _item("ESR Screen Protector", [[0, 3, "BRAND"]], asin="H3"),
        _item("Skipped title here", [], action="skipped", asin="H4"),
        _item("Gold Test Title Case", [[0, 4, "BRAND"]], asin="H5"),                     # in eval set
    ]
    synthetic = [
        _item("Caseology Silicone Case for Pixel 8", [[0, 9, "BRAND"], [10, 18, "MATERIAL"]], asin="SYN-1",
              source="synthetic", provenance={"judge_verified": False}),
        _item("Caseology Silicone Case for Pixel 9", [[0, 9, "BRAND"], [10, 18, "MATERIAL"]], asin="SYN-2",
              source="synthetic", provenance={"judge_verified": True}),                   # near dup of SYN-1
        _item("Totallee TPU Cover for Galaxy S24", [[9, 12, "MATERIAL"]], asin="SYN-3", source="synthetic"),
        _item("Moft Leather Sleeve", [[5, 12, "MATERIAL"], [0, 99, "BRAND"]], asin="SYN-4", source="synthetic"),
        _item("anker power-bank", [[0, 5, "BRAND"]], asin="SYN-5", source="synthetic"),     # dup of human
        _item("Gold test title case!", [[0, 4, "BRAND"]], asin="SYN-6", source="synthetic"),  # eval leak
    ]
    extra = [_item("ESR Screen Protector", [[0, 3, "BRAND"]], asin="E1"),
             _item("JETech Case for Pixel 8", [[0, 6, "BRAND"]], asin="E2", source="judge_corrected")]
    res = curate_training_set(human, synthetic, max_synthetic_share=0.25, extra=extra, extra_origin="judge",
                              eval_texts=["Gold Test Title Case"], near_dup_threshold=0.8)
    st = res.stats
    assert st["kept"] == {"human": 3, "judge": 1, "synthetic": 1}
    # cap = floor(0.25 * 4 / 0.75) = 1; the judge-verified synthetic item is preferred
    assert st["synthetic_cap"] == 1 and st["dropped"]["synthetic"]["over_share_cap"] == 1
    kept_syn = [it for it in res.items if it["origin"] == "synthetic"]
    assert [it["parent_asin"] for it in kept_syn] == ["SYN-2"]
    assert st["dropped"]["human"] == {"duplicate_of_human": 1, "skipped": 1, "in_eval_set": 1}
    assert st["dropped"]["judge"] == {"duplicate_of_human": 1}
    ds = st["dropped"]["synthetic"]
    assert ds["invalid_spans"] == 1 and ds["duplicate_of_human"] == 1 and ds["in_eval_set"] == 1
    assert ds["near_duplicate"] == 1
    spigen = next(it for it in res.items if it["text"].startswith("Spigen"))
    assert spigen["entities"] == [[0, 6, "BRAND"]] and spigen["timestamp"] == 5
    anker = next(it for it in res.items if it["text"].startswith("Anker"))
    assert anker["entities"] == [[0, 5, "BRAND"], [6, 16, "PRODUCT_TYPE"]]
    assert next(it for it in res.items if it["parent_asin"] == "E2")["source"] == "judge_corrected"
    assert st["synthetic_share"] == pytest.approx(1 / 5)
    assert human[2]["entities"][-1] == [0, 3, "NOPE"]  # inputs are not mutated

    ablation = curate_training_set(human, synthetic, max_synthetic_share=0.0)
    assert ablation.stats["kept"]["synthetic"] == 0
    uncapped = curate_training_set(human, synthetic, max_synthetic_share=None, near_dup_threshold=None)
    # SYN-1..3 kept; SYN-4 invalid; SYN-5 and SYN-6 duplicate human titles (no eval set given here)
    assert uncapped.stats["kept"]["synthetic"] == 3 and uncapped.stats["synthetic_share"] == round(3 / 7, 4)

    assert is_synthetic(synthetic[0]) and not is_synthetic(human[0])
    with pytest.raises(ValueError, match="synthetic"):
        assert_no_synthetic(res.items, "gold_test")
    assert_no_synthetic(human)
