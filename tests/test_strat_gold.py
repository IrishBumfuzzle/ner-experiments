"""Tests for the category-stratified gold test set (gold_test_strat): sampling
(gold_data.py prepare-strat), single-split finalize, GoldData / run_simulation
wiring, and the stratified columns in experiments/make_report.py."""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import ProductRecord
from ecommerce_ner.trainer import EcommerceNERTrainer

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


gold_data = _load("gold_data", ROOT / "scripts" / "llm_gold" / "gold_data.py")
make_report = _load("make_report", ROOT / "experiments" / "make_report.py")

CSV_COLS = ["parent_asin", "title", "brand", "price", "average_rating", "rating_number", "main_category",
            "categories", "features_text", "description_text", "embedding"]


def _write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        for asin, title, cat, n in rows:
            w.writerow([asin, title, "Brand", "\\N", "\\N", n, cat, "\\N", "\\N", "\\N", "\\N"])


def _write_gold(gold_dir, split, items):
    gold_dir.mkdir(parents=True, exist_ok=True)
    (gold_dir / f"gold_{split}.json").write_text(json.dumps(items), encoding="utf-8")


@pytest.fixture
def strat_corpus(tmp_path):
    rows = []
    for i in range(12):
        rows.append((f"P{i:03d}", f"Phone Case Model {i}", "Cell Phones & Accessories", i))
    for i in range(6):
        rows.append((f"C{i:03d}", f"Camera Strap Number {i}", "Camera & Photo", 100 + i))
    for i in range(3):  # below --min-corpus
        rows.append((f"T{i:03d}", f"Toy Robot Kit {i}", "Toys & Games", 1))
    for i in range(4):  # no category: skipped
        rows.append((f"N{i:03d}", f"Mystery Item {i}", "\\N", 1))
    rows.append(("P900", "phone case model 0", "Cell Phones & Accessories", 5))  # gold title, other ASIN
    rows.append(("P901", "Phone Case Model 1", "Cell Phones & Accessories", 5))  # repeated title in corpus
    csv_path = tmp_path / "products.csv"
    _write_csv(csv_path, rows)
    gold = tmp_path / "gold"
    _write_gold(gold, "train", [{"parent_asin": "P000", "text": "Phone Case Model 0"}])
    _write_gold(gold, "dev", [{"parent_asin": "C000", "text": "Camera Strap Number 0"}])
    _write_gold(gold, "test", [{"parent_asin": "P002", "text": "Phone Case Model 2"}])
    return csv_path, gold


def _prepare(csv_path, gold, out, **kw):
    args = argparse.Namespace(csv=str(csv_path), gold_dir=str(gold), out_dir=str(out),
                              min_corpus=kw.get("min_corpus", 5), per_category=kw.get("per_category", 4),
                              seed=kw.get("seed", 42), exclude_near_dup=kw.get("exclude_near_dup", False))
    gold_data.cmd_prepare_strat(args)
    rows = [json.loads(l) for l in open(out / "strat_inputs.jsonl", encoding="utf-8")]
    meta = [json.loads(l) for l in open(out / "strat_meta.jsonl", encoding="utf-8")]
    return rows, meta


# --------------------------------------------------------------------------- prepare-strat


def test_prepare_strat_excludes_gold_and_stratifies(strat_corpus, tmp_path):
    csv_path, gold = strat_corpus
    rows, meta = _prepare(csv_path, gold, tmp_path / "work")
    # Same schema as gold_inputs.jsonl (annotate.py input + split/source).
    assert all(set(r) == {"id", "text", "brand_hint", "category", "split", "source"} for r in rows)
    assert {r["split"] for r in rows} == {"test_strat"}
    cats = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    # Toys (3 < min_corpus) and empty-category rows are out; each category capped at per_category.
    assert set(cats) == {"Cell Phones & Accessories", "Camera & Photo"}
    assert len(cats["Cell Phones & Accessories"]) == 4 and len(cats["Camera & Photo"]) == 4
    ids = {r["id"] for r in rows}
    titles = {r["text"].lower() for r in rows}
    assert not ids & {"P000", "C000", "P002", "P900"}
    assert not titles & {"phone case model 0", "camera strap number 0", "phone case model 2"}
    assert len(titles) == len(rows)  # no repeated titles inside the sample
    assert [m["id"] for m in meta] == [r["id"] for r in rows]
    # Seeded: same output for the same seed.
    again, _ = _prepare(csv_path, gold, tmp_path / "work2")
    assert again == rows


def test_prepare_strat_takes_all_when_category_is_small(strat_corpus, tmp_path):
    csv_path, gold = strat_corpus
    rows, _ = _prepare(csv_path, gold, tmp_path / "work", per_category=40)
    by = {}
    for r in rows:
        by[r["category"]] = by.get(r["category"], 0) + 1
    assert by["Camera & Photo"] == 5            # 6 in corpus minus the gold dev ASIN
    assert by["Cell Phones & Accessories"] == 10  # 14 minus 2 gold ASINs, gold-title copy, repeated title
    info = json.loads((tmp_path / "work" / "prepare.json").read_text())
    assert info["categories"]["Camera & Photo"] == {"corpus": 6, "available": 5, "sampled": 5}


def test_prepare_strat_near_duplicates_counted_or_excluded(strat_corpus, tmp_path):
    csv_path, gold = strat_corpus
    # Digits are dropped from the key, so every "Phone Case Model N" / "Camera Strap Number N"
    # is a listing variant of a gold title.
    assert gold_data.near_dup_key("Phone Case Model 7") == gold_data.near_dup_key("phone case model 0")
    assert gold_data.near_dup_key("Toy Robot Kit") != gold_data.near_dup_key("Phone Case Model")
    rows, _ = _prepare(csv_path, gold, tmp_path / "work")
    info = json.loads((tmp_path / "work" / "prepare.json").read_text())
    assert info["near_dup_of_gold"]["n"] == len(rows) == 8      # counted, not excluded by default
    assert sorted(info["near_dup_of_gold"]["ids"]) == sorted(r["id"] for r in rows)
    rows, _ = _prepare(csv_path, gold, tmp_path / "work2", exclude_near_dup=True)
    info = json.loads((tmp_path / "work2" / "prepare.json").read_text())
    assert rows == [] and info["near_dup_of_gold"]["n"] == 0 and info["near_dup_excluded_rows"] > 0


# --------------------------------------------------------------------------- finalize --only-split


def test_finalize_only_split_writes_strat_files_only(tmp_path):
    from spacy.tokens import DocBin
    gold, work = tmp_path / "gold", tmp_path / "work"
    _write_gold(gold, "test", [{"parent_asin": "X", "text": "untouched"}])
    before = (gold / "gold_test.json").read_text()
    work.mkdir()
    inputs = [{"id": "S1", "text": "Spigen Case for iPhone 14, Black", "brand_hint": "Spigen",
               "category": "Cell Phones & Accessories", "split": "test_strat", "source": "strat"},
              {"id": "S2", "text": "Anker Power Bank", "brand_hint": "Anker", "category": "All Electronics",
               "split": "test_strat", "source": "strat"}]
    (work / "strat_inputs.jsonl").write_text("\n".join(json.dumps(r) for r in inputs) + "\n")
    (work / "strat_meta.jsonl").write_text(json.dumps({"id": "S1", "rating_number": 7}) + "\n")
    ents = {"S1": [{"text": "Spigen", "label": "BRAND"}, {"text": "Case", "label": "PRODUCT_TYPE"},
                   {"text": "iPhone 14", "label": "COMPATIBLE_DEVICE"}, {"text": "Black", "label": "COLOR_ATTR"}],
            "S2": [{"text": "Anker", "label": "BRAND"}, {"text": "Power Bank", "label": "PRODUCT_TYPE"}]}
    for p in ("a", "b"):
        with open(work / f"raw_pass_{p}.jsonl", "w") as f:
            for rid, e in ents.items():
                e = e if (p == "a" or rid == "S1") else e[:1]  # pass b disagrees on S2
                f.write(json.dumps({"id": rid, "pass": p, "entities": e, "error": None, "model": "m"}) + "\n")

    args = argparse.Namespace(out_dir=str(gold), work_dir=str(work), inputs="strat_inputs.jsonl",
                              only_split="test_strat", meta="strat_meta.jsonl")
    gold_data.cmd_finalize(args)
    items = json.loads((gold / "gold_test_strat.json").read_text())
    assert len(DocBin().from_disk(gold / "gold_test_strat.spacy")) == 2
    assert (gold / "gold_test.json").read_text() == before
    assert not (gold / "gold_report.json").exists() and (work / "finalize_report.json").exists()
    by = {i["parent_asin"]: i for i in items}
    assert by["S1"]["llm_agreement"] == 1.0 and not by["S1"]["needs_review"] and by["S1"]["rating_number"] == 7
    assert by["S2"]["llm_agreement"] < 1.0 and by["S2"]["needs_review"] and "rating_number" not in by["S2"]
    assert len(by["S1"]["entities"]) == 4

    # Writing a main split from another work dir would clobber gold_<split>.*: refused.
    with pytest.raises(SystemExit):
        gold_data.cmd_finalize(argparse.Namespace(**{**vars(args), "only_split": "test"}))


# --------------------------------------------------------------------------- GoldData / run_simulation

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
]


@pytest.fixture(scope="module")
def sim_data():
    boot = SilverAnnotationBootstrapper(config=PipelineConfig())
    rng = np.random.default_rng(0)
    records, items = {}, []
    for i, (t, b, c) in enumerate(TITLES):
        records[f"A{i:03d}"] = ProductRecord(parent_asin=f"A{i:03d}", title=t, brand=b, main_category=c,
                                             rating_number=10 * (i + 1),
                                             embedding=rng.standard_normal(768).astype(np.float32))
        items.append({"parent_asin": f"A{i:03d}", "text": t, "brand_hint": b, "category": c,
                      "entities": [list(e) for e in boot.extract_spans(t, brand_hint=b)]})
    # Strat items: not in the record cache, carry rating_number themselves.
    strat = [dict(g, parent_asin=f"S{i:03d}", rating_number=3 * i) for i, g in enumerate(items)]
    return records, items, strat


def test_gold_data_load_picks_up_strat_split(sim_data, tmp_path):
    from ecommerce_ner.simulation import GoldData
    records, items, strat = sim_data
    for split, rows in (("train", items[:6]), ("dev", items[6:8]), ("test", items[8:])):
        _write_gold(tmp_path, split, rows)
    cache = tmp_path / "gold_records"
    np.savez(cache.with_suffix(".npz"), asins=np.array(list(records)),
             embeddings=np.stack([r.embedding for r in records.values()]))
    with open(cache.with_suffix(".jsonl"), "w") as f:
        for r in records.values():
            f.write(json.dumps({"parent_asin": r.parent_asin, "title": r.title, "brand": r.brand,
                                "rating_number": r.rating_number, "main_category": r.main_category}) + "\n")
    assert GoldData.load(tmp_path).test_strat is None
    _write_gold(tmp_path, "test_strat", strat)
    data = GoldData.load(tmp_path)
    assert [g["parent_asin"] for g in data.test_strat] == [g["parent_asin"] for g in strat]
    demand = data.demand()
    assert demand["S002"] == pytest.approx(np.log1p(6)) and demand["A000"] == pytest.approx(np.log1p(10))


def test_simulation_reports_strat_metrics(sim_data, tmp_path):
    from ecommerce_ner.evaluation import evaluate_detailed
    from ecommerce_ner.model import EcommerceNERModel
    from ecommerce_ner.simulation import GoldData, SimulationConfig, run_simulation, start_model_dir
    records, items, strat = sim_data
    cfg = SimulationConfig(strategy="random", seed=0, n_seed=4, budget=2, n_rounds=1, start_epochs=1,
                           retrain_epochs=1)
    plain = GoldData(pool=items[:8], dev=items[8:], test=items[8:], records=records)
    res = run_simulation(cfg, plain, tmp_path / "cache", None)
    assert "final_strat_f" not in res and all("test_strat" not in c for c in res["curve"])

    data = GoldData(pool=items[:8], dev=items[8:], test=items[8:], records=records, test_strat=strat)
    res = run_simulation(cfg, data, tmp_path / "cache", None)
    assert all(c["test_strat"]["n_docs"] == len(strat) for c in res["curve"])
    last = res["curve"][-1]["test_strat"]
    assert res["final_strat_f"] == last["ents_f"] and res["final_strat_macro_f"] == last["macro_f"]
    assert res["final_strat_category_f_std"] == last["category_f_std"]
    # Round 0 is the cached start model scored on the strat items.
    start = EcommerceNERModel.load(start_model_dir(tmp_path / "cache", 0, 4))
    assert res["curve"][0]["test_strat"]["ents_f"] == evaluate_detailed(start, strat)["ents_f"]


def test_category_std_uses_min_category_docs(sim_data, tmp_path):
    from ecommerce_ner.evaluation import evaluate_detailed
    from ecommerce_ner.model import EcommerceNERModel
    _, items, _ = sim_data
    cfg = PipelineConfig(output_dir=tmp_path / "d", models_dir=tmp_path / "m", latest_model_dir=tmp_path / "m/l")
    model, _ = EcommerceNERTrainer(cfg).train(items, val_data=items, n_epochs=1, output_dir=cfg.latest_model_dir)
    many = [dict(g, category=f"cat{i % 3}") for i in range(4) for g in items][:30]  # 10 docs per category
    m = evaluate_detailed(model, many)
    assert m["n_categories_scored"] == 3
    m = evaluate_detailed(model, many[:25])  # cat2 drops to 8 docs -> not scored
    assert m["n_categories_scored"] == 2
    assert "per_doc" not in m
    d = evaluate_detailed(model, many, per_doc=True)["per_doc"]
    assert len(d) == len(many) and {x["category"] for x in d} == {"cat0", "cat1", "cat2"}
    tot = {k: sum(x[k] for x in d) for k in ("tp", "fp", "fn")}
    p = tot["tp"] / max(tot["tp"] + tot["fp"], 1)
    r = tot["tp"] / max(tot["tp"] + tot["fn"], 1)
    assert evaluate_detailed(model, many)["ents_f"] == pytest.approx(2 * p * r / (p + r) if p + r else 0.0, abs=1e-4)


def test_bootstrap_category_f_and_agreement_correlation():
    from ecommerce_ner.evaluation import bootstrap_category_f
    rng = np.random.default_rng(0)
    docs = []
    for cat, p_err in (("A", 0.1), ("B", 0.3), ("C", 0.5)):
        for _ in range(40):
            tp = int(rng.integers(1, 5))
            docs.append({"category": cat, "tp": tp, "fp": int(rng.random() < p_err), "fn": int(rng.random() < p_err)})
    docs += [{"category": "tiny", "tp": 0, "fp": 1, "fn": 1}] * 3   # < min docs: not in the std
    b = bootstrap_category_f(docs, n_boot=200, seed=1)
    assert b == bootstrap_category_f(docs, n_boot=200, seed=1)       # seeded
    assert set(b["per_category"]) == {"A", "B", "C", "tiny"}
    assert b["per_category"]["A"]["n_docs"] == 40
    for ci in (b["ents_f"], b["category_f_std"], b["per_category"]["A"]):
        assert 0.0 <= ci["lo"] <= ci["hi"] <= 1.0
    assert b["per_category"]["A"]["lo"] > b["per_category"]["C"]["hi"]  # clearly separated categories
    assert b["category_f_std"]["lo"] > 0.0

    per_cat = {c: {"f": f, "n_docs": 40} for c, f in (("A", 0.9), ("B", 0.8), ("C", 0.7), ("D", 0.6))}
    per_cat["tiny"] = {"f": 0.0, "n_docs": 3}
    r = gold_data.agreement_vs_f1({"A": 0.95, "B": 0.9, "C": 0.85, "D": 0.8, "tiny": 0.1}, per_cat, 10)
    assert r["n_categories"] == 4 and r["pearson_r"] == pytest.approx(1.0) and r["spearman_rho"] == pytest.approx(1.0)
    assert gold_data.agreement_vs_f1({"A": 0.9}, per_cat, 10)["pearson_r"] is None


# --------------------------------------------------------------------------- make_report


def _run(arm, seed, f, strat=None):
    test = {"ents_f": f, "macro_f": f, "category_f_std": 0.1, "demand_weighted_f": f, "per_label": {}}
    curve = [{"labels": 100, "test": test}]
    r = {"arm": arm, "config": {"seed": seed, "replay_ratio": 0.25, "budget": 50}, "curve": curve,
         "final_test_f": f, "auc_f": f, "final_macro_f": f, "final_category_f_std": 0.1, "wall_time_s": 1.0}
    if strat is not None:
        curve[0]["test_strat"] = {"per_category": {"Camera & Photo": {"f": strat, "n_docs": 40},
                                                   "Tiny": {"f": 0.0, "n_docs": 3}}}
        r.update(final_strat_f=strat, final_strat_macro_f=strat, final_strat_category_f_std=1 - strat)
    return r


def test_report_strat_columns_and_paired_test(tmp_path):
    runs = [_run("random", s, 0.7, strat=0.6 + s / 100) for s in range(6)] + \
           [_run("x", s, 0.8, strat=0.7 + s / 100 + (s % 2) / 1000) for s in range(6)]
    st = make_report.strat_summary(runs, "random")
    x = st[("x", 0.25, 50)]
    assert x["vs_strat_macro_f"]["mean_diff"] == pytest.approx(0.1, abs=1e-3)
    assert x["vs_strat_category_f_std"]["mean_diff"] == pytest.approx(-0.1, abs=1e-3)
    assert x["vs_strat_macro_f"]["p_value"] < 0.05
    d = tmp_path / "runs"
    d.mkdir()
    for i, r in enumerate(runs):
        (d / f"{i}.json").write_text(json.dumps(r))
    lines = make_report.runs_section("## T", d, "random", "intro")
    header = next(l for l in lines if l.startswith("| Arm | Seeds"))
    assert "Strat macro F1" in header and "Strat cat. F1 std" in header
    sep = lines[lines.index(header) + 1]
    assert sep.count("---") == header.count(" |")
    row = next(l for l in lines if l.startswith("| x |"))
    assert row.count(" |") == header.count(" |") and "(p=" in row
    cat_header = next(l for l in lines if "Camera & Photo" in l)
    assert "Tiny" not in cat_header

    # A group mixing old (no strat) and new runs is marked [k/N]; Δ shows the smaller n of pairs.
    d3 = tmp_path / "mixed"
    d3.mkdir()
    mixed = [_run("random", s, 0.7, strat=0.6 + s / 100) for s in range(6)] + \
            [_run("x", s, 0.8, strat=(0.7 + s / 100 if s < 2 else None)) for s in range(6)]
    st = make_report.strat_summary(mixed, "random")[("x", 0.25, 50)]
    assert st["n_strat_seeds"] == 2 and st["n_seeds"] == 6
    assert st["vs_strat_macro_f"]["n_pairs"] == 2
    for i, r in enumerate(mixed):
        (d3 / f"{i}.json").write_text(json.dumps(r))
    lines = make_report.runs_section("## T", d3, "random", "intro")
    row = next(l for l in lines if l.startswith("| x |"))
    assert "[2/6]" in row and "n=2" in row
    assert "[" not in next(l for l in lines if l.startswith("| random |")).split("|")[9]

    # Runs without strat metrics keep the original table.
    d2 = tmp_path / "plain"
    d2.mkdir()
    for i, r in enumerate([_run("random", s, 0.7) for s in range(3)]):
        (d2 / f"{i}.json").write_text(json.dumps(r))
    lines = make_report.runs_section("## T", d2, "random", "intro")
    assert not any("Strat" in l for l in lines)
