"""Tests for the Phase 4 gold subset tool and the phase4_eval scoring helpers."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


subset_tools = _load("subset_tools", ROOT / "scripts" / "llm_gold" / "subset_tools.py")
phase4 = _load("phase4_eval", ROOT / "experiments" / "phase4_eval.py")


def _item(asin, text, entities=()):
    return {"parent_asin": asin, "text": text, "category": "Cell Phones & Accessories",
            "entities": [list(e) for e in entities]}


@pytest.fixture
def gold_dir(tmp_path):
    """Reference gold: 40 train, 6 dev, 5 test ids."""
    d = tmp_path / "gold"
    d.mkdir()
    splits = {"train": [f"T{i:03d}" for i in range(40)], "dev": [f"D{i}" for i in range(6)],
              "test": [f"X{i}" for i in range(5)]}
    for split, ids in splits.items():
        (d / f"gold_{split}.json").write_text(json.dumps([_item(i, f"title {i}") for i in ids]))
    return d


def _source_rows(gold_dir):
    rows = []
    for split in ("train", "dev", "test"):
        for it in json.loads((gold_dir / f"gold_{split}.json").read_text()):
            rows.append({"id": it["parent_asin"], "text": f"full {it['parent_asin']}", "brand_hint": "B",
                         "category": "C", "split": split, "source": "random"})
    return rows


# --------------------------------------------------------------------------- subset_tools

def test_select_ids_keeps_eval_splits_and_samples_train(gold_dir):
    split_ids = subset_tools.gold_split_ids(gold_dir)
    sel = subset_tools.select_ids(split_ids, n_train=10, seed=7)
    assert {i for i, s in sel.items() if s == "dev"} == set(split_ids["dev"])
    assert {i for i, s in sel.items() if s == "test"} == set(split_ids["test"])
    train = {i for i, s in sel.items() if s == "train"}
    assert len(train) == 10 and train <= set(split_ids["train"])
    # deterministic, independent of file order, seed-dependent
    shuffled = dict(split_ids, train=list(reversed(split_ids["train"])))
    assert subset_tools.select_ids(shuffled, n_train=10, seed=7) == sel
    assert subset_tools.select_ids(split_ids, n_train=10, seed=8) != sel


def test_select_ids_rejects_overlap_and_oversized_sample(gold_dir):
    split_ids = subset_tools.gold_split_ids(gold_dir)
    with pytest.raises(ValueError, match="both"):
        subset_tools.select_ids(dict(split_ids, dev=split_ids["dev"] + ["T000"]), n_train=5)
    with pytest.raises(ValueError, match="only 40"):
        subset_tools.select_ids(split_ids, n_train=41)


def test_build_inputs_preserves_ids_splits_and_orders_eval_first(gold_dir):
    sel = subset_tools.select_ids(subset_tools.gold_split_ids(gold_dir), n_train=10, seed=0)
    source = _source_rows(gold_dir)
    source[0]["split"] = "test"  # a source row with a wrong split gets the gold split
    rows = subset_tools.build_inputs(source, sel)
    assert {r["id"]: r["split"] for r in rows} == sel
    assert [r["split"] for r in rows] == ["test"] * 5 + ["dev"] * 6 + ["train"] * 10
    assert all(r["text"] == f"full {r['id']}" and r["brand_hint"] == "B" for r in rows)
    with pytest.raises(KeyError, match="missing"):
        subset_tools.build_inputs([r for r in source if r["id"] != "X0"], sel)


def test_make_inputs_cli_rename_and_check(gold_dir, tmp_path):
    src = tmp_path / "src.jsonl"
    subset_tools.write_jsonl(src, _source_rows(gold_dir))
    out_dir = tmp_path / "gold_ext"
    subset_tools.main(["make-inputs", "--source", str(src), "--out", str(out_dir / "gold_inputs.jsonl"),
                       "--reference", str(gold_dir), "--n-train", "12", "--seed", "3"])
    rows = subset_tools.read_jsonl(out_dir / "gold_inputs.jsonl")
    assert len(rows) == 5 + 6 + 12

    # simulate finalize: gold_<split>.json from the inputs, then rename train -> train_subset
    for split in ("train", "dev", "test"):
        items = [_item(r["id"], r["text"]) for r in rows if r["split"] == split]
        (out_dir / f"gold_{split}.json").write_text(json.dumps(items))
    (out_dir / "gold_train.spacy").write_bytes(b"x")
    (out_dir / "gold_report.json").write_text(json.dumps({"splits": {"train": {"records": 12}},
                                                          "silver_vs_gold": {}}))
    assert subset_tools.rename_split(out_dir) == ["gold_train_subset.json", "gold_train_subset.spacy"]
    assert not (out_dir / "gold_train.json").exists()
    report = json.loads((out_dir / "gold_report.json").read_text())
    assert report["splits"] == {"train_subset": {"records": 12}} and "silver_vs_gold" not in report
    assert subset_tools.rename_split(out_dir) == []  # idempotent

    check = subset_tools.check_subset_dir(out_dir, gold_dir)
    assert check["ok"], check["problems"]
    assert check["splits"]["dev"]["missing_vs_reference"] == 0
    assert check["splits"]["train_subset"]["records"] == 12


def test_check_detects_leakage_and_foreign_ids(gold_dir, tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    (d / "gold_dev.json").write_text(json.dumps([_item("D0", "a"), _item("D1", "b")]))
    (d / "gold_test.json").write_text(json.dumps([_item("X0", "c")]))
    # D0 is a dev id placed in the training subset; ZZZ exists nowhere in the reference
    (d / "gold_train_subset.json").write_text(json.dumps([_item("T001", "d"), _item("D0", "a"), _item("ZZZ", "e")]))
    check = subset_tools.check_subset_dir(d, gold_dir)
    assert not check["ok"]
    text = " ".join(check["problems"])
    assert "leakage: D0" in text and "reference dev/test ids" in text and "not in reference train" in text
    assert check["splits"]["test"]["missing_vs_reference"] == 4  # reported, not failed on its own


# --------------------------------------------------------------------------- phase4_eval helpers

def test_title_boundaries_and_part_of():
    titles = [_item("A", "Spigen Case "), _item("B", "Other")]
    full = [_item("A", "Spigen Case | TPU body, 20W"), _item("B", "Mismatch | x"), _item("C", "no title")]
    b = phase4.title_boundaries(full, titles)
    assert b == {"A": len("Spigen Case")}
    assert phase4.part_of((0, 6, "BRAND"), b["A"]) == "title"
    assert phase4.part_of((14, 17, "MATERIAL"), b["A"]) == "description"
    assert phase4.part_of((7, 15, "X"), b["A"]) == "straddle"


def test_match_counts_restricts_labels_and_splits_parts():
    pred = {(0, 6, "BRAND"), (7, 11, "PRODUCT_TYPE"), (14, 17, "MATERIAL"), (24, 27, "TECH_SPEC")}
    gold = {(0, 6, "BRAND"), (14, 17, "MATERIAL"), (19, 23, "PRODUCT_TYPE"), (24, 27, "TECH_SPEC")}
    counts = phase4.match_counts([(pred, gold, 11)], labels=["BRAND", "PRODUCT_TYPE", "MATERIAL"])
    assert "TECH_SPEC" not in counts["all"]
    assert counts["all"]["BRAND"] == [1, 0, 0]
    assert counts["all"]["PRODUCT_TYPE"] == [0, 1, 1]
    assert counts["title"]["PRODUCT_TYPE"] == [0, 1, 0]
    assert counts["description"]["PRODUCT_TYPE"] == [0, 0, 1]
    assert counts["description"]["MATERIAL"] == [1, 0, 0]
    s = phase4.summarize_counts(counts["all"], ["BRAND", "PRODUCT_TYPE", "MATERIAL", "COLOR_ATTR"])
    assert s["ents_p"] == pytest.approx(2 / 3, abs=1e-4) and s["ents_r"] == pytest.approx(2 / 3, abs=1e-4)
    assert s["per_label"]["COLOR_ATTR"]["support"] == 0
    assert s["macro_f"] == pytest.approx((1 + 0 + 1) / 3, abs=1e-4)  # labels without support excluded


def test_drop_labels_and_corpus_span_f1():
    items = [_item("A", "x", [(0, 1, "BRAND"), (2, 3, "TECH_SPEC")])]
    assert phase4.drop_labels(items, {"TECH_SPEC"})[0]["entities"] == [[0, 1, "BRAND"]]
    assert items[0]["entities"][1][2] == "TECH_SPEC"  # input untouched
    res = phase4.corpus_span_f1([({(0, 1, "BRAND"), (2, 3, "TECH_SPEC")}, {(0, 1, "BRAND"), (2, 4, "TECH_SPEC")})])
    assert res["overall"] == 0.5
    assert res["per_label"]["BRAND"]["f1"] == 1.0 and res["per_label"]["TECH_SPEC"]["f1"] == 0.0


def test_score_end_to_end_with_rule_model():
    import spacy

    nlp = spacy.blank("en")
    ruler = nlp.add_pipe("entity_ruler", name="ner")
    ruler.add_patterns([{"label": "BRAND", "pattern": "Spigen"}, {"label": "MATERIAL", "pattern": "TPU"},
                        {"label": "TECH_SPEC", "pattern": "20W"}])
    model = SimpleNamespace(nlp=nlp)
    text = "Spigen Case | TPU body , 20W"
    items = [_item("A", text, [(0, 6, "BRAND"), (7, 11, "PRODUCT_TYPE"), (14, 17, "MATERIAL"), (25, 28, "TECH_SPEC")])]
    labels = ["BRAND", "PRODUCT_TYPE", "COMPATIBLE_DEVICE", "MATERIAL", "COLOR_ATTR"]
    s = phase4.score(model, items, labels, boundaries={"A": 11})
    assert s["n_gold"] == 3 and s["n_pred"] == 2  # TECH_SPEC ignored on both sides
    assert s["per_label"]["PRODUCT_TYPE"]["r"] == 0.0
    assert s["parts"]["title"]["per_label"]["BRAND"]["f"] == 1.0
    assert s["parts"]["description"]["per_label"]["MATERIAL"]["f"] == 1.0
    assert s["n_docs_with_description"] == 1
    six = phase4.score(model, items, labels + ["TECH_SPEC"])
    assert six["per_label"]["TECH_SPEC"]["f"] == 1.0 and "parts" not in six


def test_full_text_matches_product_record_and_truncates():
    from ecommerce_ner.data_loader import ProductRecord

    rec = ProductRecord(parent_asin="A", title="Spigen Case ", brand="Spigen", features_text="TPU body 20W",
                        description_text="Fits iPhone 14")
    assert subset_tools.full_text(rec.title, ["TPU body", " 20W"], ["Fits iPhone 14"]) == rec.full_text
    assert subset_tools.full_text("Case", [], "\\N") == "Case"
    long = subset_tools.full_text("Case", ["word " * 50], [], max_chars=30)
    assert len(long) <= 30 and not long.endswith(" ") and long.startswith("Case | word")


def test_filter_meta_and_add_descriptions(tmp_path):
    lines = [json.dumps({"parent_asin": "A", "title": "t", "features": ["Soft TPU"], "description": ["For iPhone 14"],
                         "images": ["big"]}),
             json.dumps({"parent_asin": "Z", "features": ["x"]}), "not json", ""]
    meta = {m["parent_asin"]: m for m in subset_tools.filter_meta(lines, {"A", "B"})}
    assert list(meta) == ["A"] and "images" not in meta["A"]
    rows = [{"id": "A", "text": "Spigen Case", "split": "test"}, {"id": "B", "text": "Other", "split": "train"}]
    out = subset_tools.add_descriptions(rows, meta)
    assert [(r["id"], r["split"]) for r in out] == [("A", "test"), ("B", "train")]
    assert out[0]["text"] == "Spigen Case | Soft TPU | For iPhone 14" and out[1]["text"] == "Other"
    assert rows[0]["text"] == "Spigen Case"  # inputs untouched
    # the title boundary used for part-wise scoring lines up with the built text
    b = phase4.title_boundaries([_item("A", out[0]["text"])], [_item("A", "Spigen Case")])
    assert out[0]["text"][:b["A"]] == "Spigen Case"


def test_text_coverage_and_require_flag(tmp_path):
    titles = [{"id": "A", "text": "Spigen Case "}, {"id": "B", "text": "Other"}, {"id": "C", "text": "Zed"}]
    full = [{"id": "A", "text": "Spigen Case | TPU"}, {"id": "B", "text": "Other"},
            {"id": "C", "text": "Different"}, {"id": "D", "text": "x"}]
    cov = subset_tools.text_coverage(full, titles)
    assert cov == {"beyond_title": 1, "same_as_title": 1, "title_mismatch": 1, "no_title_row": 1, "rows": 4}
    t, f = tmp_path / "t.jsonl", tmp_path / "f.jsonl"
    subset_tools.write_jsonl(t, titles)
    subset_tools.write_jsonl(f, [r for r in full if r["id"] == "B"])
    with pytest.raises(SystemExit, match="beyond its title"):
        subset_tools.main(["coverage", "--inputs", str(f), "--titles", str(t), "--require"])
    subset_tools.main(["coverage", "--inputs", str(f), "--titles", str(t)])  # report only


def test_render_markdown_reports_blocked_full_text(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({
        "status": "blocked", "reason": "no description text", "evidence": {"beyond_title": 0},
        "to_unblock": "supply metadata."}))
    res = {"generated_at": "now", "ext": {"status": "missing", "reason": "x"},
           "full": {"status": "missing", "reason": "gold_test.json not found",
                    **json.loads((tmp_path / "status.json").read_text())}}
    md = phase4.render_markdown(res)
    assert "Not available (blocked): no description text." in md
    assert "beyond_title = 0" in md and "To unblock: supply metadata." in md


# --------------------------------------------------------------------------- annotator control helpers

def test_title_part_agreement_compares_title_part_only():
    title = "Spigen Case"
    full = [_item("A", title + " | TPU body, 20W", [(0, 6, "BRAND"), (7, 11, "PRODUCT_TYPE"), (14, 17, "MATERIAL")]),
            _item("B", "Other | x", [(0, 5, "BRAND")]),            # full text does not start with the title: skipped
            _item("C", "no title row | y", [(0, 2, "BRAND")])]     # no title item: skipped
    titles = [_item("A", title, [(0, 6, "BRAND"), (7, 11, "MATERIAL")]), _item("B", "Different", [(0, 5, "BRAND")])]
    res = phase4.title_part_agreement(full, titles)
    assert res["n_records"] == 1
    assert res["n_description_spans"] == 1 and res["n_straddling_spans"] == 0
    # the description-part MATERIAL span is not compared; title part has BRAND (match) and PRODUCT_TYPE (vs MATERIAL)
    assert res["overall"] == 0.5
    assert res["per_label"]["BRAND"]["f1"] == 1.0 and res["per_label"]["PRODUCT_TYPE"]["f1"] == 0.0
    assert phase4.title_part_spans([(0, 6, "A"), (14, 17, "B"), (7, 15, "C")], 11) == {(0, 6, "A")}


def test_compact_detailed_keeps_headline_fields():
    detailed = {"ents_p": 0.8, "ents_r": 0.7, "ents_f": 0.75, "macro_f": 0.7, "per_label": {}, "raw_ents_f": 0.7,
                "per_category": {"x": 1}, "per_doc": [1], "n_docs": 3}
    out = phase4.compact_detailed(detailed)
    assert out["raw_ents_f"] == 0.7 and out["ents_f"] == 0.75 and "per_category" not in out and "per_doc" not in out


def test_caveat_and_render_cover_the_annotator_control():
    base = phase4._base_labels()
    row = lambda f: {"ents_p": f, "ents_r": f, "ents_f": f, "macro_f": f, "raw_ents_p": f, "raw_ents_r": f,  # noqa: E731
                     "raw_ents_f": f, "gold_snap_altered_frac": 0.1, "n_gold_spans_raw": 10, "n_docs": 5,
                     "per_label": {lab: {"p": f, "r": f, "f": f, "support": 4} for lab in base}}
    parts = {"title": row(0.8), "description": row(0.6)}
    agree = {"dev": {"overall": 0.7, "n_records": 5, "per_label": {}}, "test": {"overall": 0.72, "n_records": 5, "per_label": {}}}
    ann = {"finalize_report": {}, "per_split": {"dev": {"records": 5, "label_counts": {"BRAND": 2}}},
           "pass_agreement_corpus": {"overall": 0.8, "n_records": 5, "per_label": {}}}
    full = {"annotation": ann, "n_docs_with_description": 4,
            "title_9b": {"annotation": ann, "agreement_vs_35b": agree,
                         "full_text_title_part_vs_title_9b": {"test": {"overall": 0.9, "n_records": 5,
                                                                      "n_description_spans": 7}}},
            "tests": {k: {"description": d, "n_docs": 5} for k, d in phase4.FULL_TESTS.items()},
            "eval": {"full": {"gold_full_test": dict(row(0.7), parts=parts), "title_35b_test": row(0.5),
                              "title_9b_test": row(0.65)},
                     "ctrl_gold": {"gold_full_test": row(0.4), "title_35b_test": row(0.8), "title_9b_test": row(0.6)}},
            "seeds": {}}
    text = phase4.caveat_paragraph(full)
    assert "annotator difference" in text and "Qwen3.5-9B" in text and "dev 0.700, test 0.720" in text
    assert "0.650 on the 9B title test but 0.500 on the same titles with 35B" in text and "-0.300 against the 35B gold" in text
    assert "0.800 on the title part and 0.600 on the description part" in text
    md = phase4.render_markdown({"generated_at": "now", "ext": {"status": "missing", "reason": "x"}, "full": full})
    assert "Same-annotator control" in md and "caveat" in md.lower() and "title_9b_test" in md
    assert "not available yet" in phase4.caveat_paragraph({"title_9b": {"status": "missing"}})


def test_caveat_flags_partial_9b_control_and_uses_matched_titles():
    base = phase4._base_labels()
    row = lambda f: {"ents_f": f, "per_label": {lab: {"f": f, "support": 1} for lab in base}}  # noqa: E731
    full = {"title_9b": {"agreement_vs_35b": {"test": {"overall": 0.8, "n_records": 40, "per_label": {}}}},
            "tests": {"title_9b_test": {"n_docs": 40}, "title_35b_test": {"n_docs": 500}},
            "eval": {"full": {"title_35b_matched": row(0.7), "title_9b_test": row(0.75)},
                     "ctrl_gold": {"title_35b_matched": row(0.8), "title_9b_test": row(0.75)}}}
    text = phase4.caveat_paragraph(full)
    assert "covers only 40 of the 500 test titles" in text
    assert "full minus control is -0.100 against the 35B gold and +0.000 against the 9B gold" in text
