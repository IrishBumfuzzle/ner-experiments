"""Tests for the LLM gold-annotation helpers in scripts/llm_gold/."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "llm_gold"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gold_data = _load("gold_data")
annotate = _load("annotate")


def test_align_repeated_mentions_get_distinct_spans():
    text = "Spigen Case - Black/Black/Stealth"
    spans, unaligned = gold_data.align_mentions(text, [
        {"text": "Spigen", "label": "BRAND"},
        {"text": "Case", "label": "PRODUCT_TYPE"},
        {"text": "Black", "label": "COLOR_ATTR"},
        {"text": "Black", "label": "COLOR_ATTR"},
        {"text": "Stealth", "label": "COLOR_ATTR"},
    ])
    assert unaligned == []
    assert [(text[s:e], l) for s, e, l in spans] == [
        ("Spigen", "BRAND"), ("Case", "PRODUCT_TYPE"), ("Black", "COLOR_ATTR"),
        ("Black", "COLOR_ATTR"), ("Stealth", "COLOR_ATTR"),
    ]
    assert spans[2][0] != spans[3][0]


def test_align_out_of_order_case_insensitive_and_unfound():
    text = "Clear Case for iPhone 14 by ESR"
    spans, unaligned = gold_data.align_mentions(text, [
        {"text": "ESR", "label": "BRAND"},
        {"text": "iphone 14", "label": "COMPATIBLE_DEVICE"},  # wrong case, earlier than cursor
        {"text": " Clear,", "label": "COLOR_ATTR"},            # edge whitespace/punctuation
        {"text": "Pixel 8", "label": "COMPATIBLE_DEVICE"},    # hallucinated
    ])
    assert [(text[s:e], l) for s, e, l in spans] == [
        ("Clear", "COLOR_ATTR"), ("iPhone 14", "COMPATIBLE_DEVICE"), ("ESR", "BRAND"),
    ]
    assert unaligned == [{"text": "Pixel 8", "label": "COMPATIBLE_DEVICE"}]


def test_align_never_overlaps():
    text = "Case Case"
    spans, unaligned = gold_data.align_mentions(text, [{"text": "Case", "label": "PRODUCT_TYPE"}] * 3)
    assert spans == [(0, 4, "PRODUCT_TYPE"), (5, 9, "PRODUCT_TYPE")]
    assert len(unaligned) == 1


def test_span_f1():
    a = [(0, 4, "BRAND"), (5, 9, "PRODUCT_TYPE")]
    assert gold_data.span_f1(a, a) == 1.0
    assert gold_data.span_f1([], []) == 1.0
    assert gold_data.span_f1(a, [(0, 4, "BRAND")]) == pytest.approx(2 / 3)
    assert gold_data.span_f1(a, [(0, 4, "MATERIAL")]) == 0.0


def test_few_shot_examples_are_exact_in_order_substrings():
    for title, _, _, ents in annotate.FEW_SHOT:
        cursor = 0
        for mention, label in ents:
            assert label in annotate.LABELS
            i = title.find(mention, cursor)
            assert i >= 0, (mention, title)
            cursor = i + len(mention)


def test_pass_b_reverses_demonstrations_but_keeps_prefix():
    rec = {"id": "X", "text": "Anker Cable", "brand_hint": "Anker", "category": ""}
    ma = annotate.build_messages(rec, "a")
    mb = annotate.build_messages(rec, "b")
    assert ma[0] == mb[0] and ma[-1] == mb[-1]
    assert ma[1] != mb[1]
    assert "Seller brand (metadata): Anker" in ma[-1]["content"]
    assert "Category: (unknown)" in ma[-1]["content"]
