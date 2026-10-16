"""experiments/badge_scale_report.py on synthetic run files (no plotting dependency needed)."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ecommerce_ner.study_stats import paired_wilcoxon

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
spec = importlib.util.spec_from_file_location("badge_scale_report", EXPERIMENTS / "badge_scale_report.py")
rep = importlib.util.module_from_spec(spec)
sys.modules["badge_scale_report"] = rep
spec.loader.exec_module(rep)

LABELS = [50_000, 60_000, 70_000]
STRATA = ["Cases", "Chargers", "uncategorised"]


def _run(backbone, sampler, seed, batch, loss_off, f_off, cat_off=None, complete=True, picks=None):
    rng = np.random.default_rng(seed * 7 + (sampler == "badge"))
    curve = []
    for r, labels in enumerate(LABELS):
        base_loss = 5.0 - 0.5 * r
        per_cat = {s: {"f": 0.7 + 0.02 * r + (cat_off or {}).get(s, 0.0) * (sampler == "badge") + float(rng.normal(0, 1e-4)),
                       "p": 0.7, "r": 0.7, "n_docs": 500} for s in STRATA}
        entry = {"round": r, "labels": labels, "train_loss": base_loss * 0.5, "test_loss": base_loss + loss_off * r,
                 "test": {"ents_f": 0.7 + 0.02 * r + f_off * r, "macro_f": 0.7, "per_category": per_cat, "per_label": {},
                          "per_category_l2": {"All": {"f": 0.7 + 0.03 * r * (sampler == "badge"), "p": 0.7, "r": 0.7,
                                                      "n_docs": 1500}}}}
        if r:
            share = picks or {"Cases": 0.5, "Chargers": 0.3, "uncategorised": 0.2}
            entry["selected"] = {"n": 10, "by_stratum": {s: int(100 * v) for s, v in share.items()},
                                 "by_stratum_l2": {"All": 100},
                                 "near_dup_rate": 0.1, "asins": []}
        curve.append(entry)
    return {"arm": sampler, "complete": complete, "curve": curve,
            "config": {"backbone": backbone, "sampler": sampler, "seed": seed, "batch": batch, "n_base": 50_000}}


def _write(root, run):
    c = run["config"]
    p = root / c["backbone"] / f"b{c['batch']}" / f"{c['sampler']}_seed{c['seed']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(run))


@pytest.fixture()
def runs_dir(tmp_path):
    root = tmp_path / "runs"
    for seed in range(8):
        _write(root, _run("spacy", "random", seed, 10_000, 0.0, 0.0))
        _write(root, _run("spacy", "badge", seed, 10_000, -0.02, 0.003, cat_off={"Cases": 0.05, "Chargers": -0.02},
                          picks={"Cases": 0.2, "Chargers": 0.3, "uncategorised": 0.5}))
    _write(root, _run("spacy", "badge", 99, 10_000, -0.02, 0.003))                    # no random partner
    _write(root, _run("spacy", "random", 5, 5_000, 0.0, 0.0, complete=False))          # incomplete
    return root


def test_load_and_pairing(runs_dir):
    runs, incomplete = rep.load_scale_runs(runs_dir)
    assert len(runs) == 17 and incomplete == 1
    grid = rep.cells(runs)
    assert set(grid) == {("spacy", 10_000)}
    pairs, unpaired = rep.paired_by_seed(grid[("spacy", 10_000)])
    assert sorted(pairs) == list(range(8)) and unpaired == [99]


def test_gap_wins_and_wilcoxon_sign_convention(runs_dir):
    runs, _ = rep.load_scale_runs(runs_dir)
    pairs, _ = rep.paired_by_seed(rep.cells(runs)[("spacy", 10_000)])
    rows = rep.gap_rows(pairs)
    assert len(rows) == 8
    # test loss: BADGE lower by 0.02 * r; AUC over labels 50k..70k with r = 0,1,2 -> mean of trapezoid = -0.02 * 1.0
    assert all(r["auc_test_loss"] == pytest.approx(-0.02, abs=1e-9) for r in rows)
    assert all(r["final_test_loss"] == pytest.approx(-0.04) for r in rows)
    assert rep.seeds_won(rows, "auc_test_loss", "test_loss") == 8       # negative gap = BADGE better for a loss
    assert rep.seeds_won(rows, "auc_f1", "f1") == 8
    w = rep.wilcoxon_rows(pairs)
    assert w["test_loss"]["mean_diff"] == pytest.approx(-0.02, abs=1e-9) and w["f1"]["mean_diff"] == pytest.approx(0.003, abs=1e-9)
    assert w["test_loss"]["n_pairs"] == 8
    # same machinery as study_stats
    ref = paired_wilcoxon([rep.run_auc(b, "f1") for b, _ in pairs.values()], [rep.run_auc(r, "f1") for _, r in pairs.values()])
    assert w["f1"]["p_value"] == ref["p_value"]


def test_subcategory_gap_and_oversampling(runs_dir):
    runs, _ = rep.load_scale_runs(runs_dir)
    pairs, _ = rep.paired_by_seed(rep.cells(runs)[("spacy", 10_000)])
    sub = {s["subcategory"]: s for s in rep.subcategory_gap(pairs)}
    assert sub["Cases"]["gap"] == pytest.approx(0.05, abs=1e-3) and sub["Chargers"]["gap"] == pytest.approx(-0.02, abs=1e-3)
    assert sub["Cases"]["seeds_badge_better"] == 8 and sub["Chargers"]["seeds_badge_better"] == 0
    assert rep.subcategory_gap(pairs)[0]["subcategory"] == "Cases"          # sorted by gap
    over = {o["subcategory"]: o for o in rep.oversampling_rows(pairs)}
    assert over["uncategorised"]["badge"] == pytest.approx(0.5) and over["uncategorised"]["random"] == pytest.approx(0.2)
    assert over["uncategorised"]["ratio"] == pytest.approx(2.5) and over["Cases"]["ratio"] == pytest.approx(0.4)
    assert rep.mean_near_dup([p[0] for p in pairs.values()]) == pytest.approx(0.1)
    l2 = rep.subcategory_gap(pairs, level=2)
    assert [s["subcategory"] for s in l2] == ["All"] and l2[0]["gap"] == pytest.approx(0.06)
    assert rep.oversampling_rows(pairs, level=2)[0]["ratio"] == pytest.approx(1.0)


def test_report_markdown_and_main(runs_dir, tmp_path):
    out = tmp_path / "REPORT.md"
    rep.main(["--runs-dir", str(runs_dir), "--out", str(out), "--no-plots"])
    text = out.read_text()
    for header in ("# BADGE vs random at scale", "## Overview", "## spacy, batch 10000", "### Per-seed gap, BADGE - random",
                   "Final-round F1 gap per level 2 sub-category", "Final-round F1 gap per level 3 sub-category",
                   "What each sampler picked, level 2", "What each sampler picked, level 3"):
        assert header in text
    assert "8 paired seeds" in text and "excluded): [99]" in text and "1 incomplete" in text
    assert "8/8" in text                       # seeds won
    assert "![" not in text                    # --no-plots
    assert "n = 8 seeds" in text


def test_plots_written_when_matplotlib_available(runs_dir, tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "docs" / "REPORT.md"
    rep.main(["--runs-dir", str(runs_dir), "--out", str(out), "--plots-dir", str(tmp_path / "docs" / "plots")])
    pngs = sorted(p.name for p in (tmp_path / "docs" / "plots").glob("*.png"))
    assert pngs == ["curves_spacy_b10000.png", "seed_gap_spacy_b10000.png", "subcategory_gap_l2_spacy_b10000.png",
                    "subcategory_gap_l3_spacy_b10000.png"]
    assert "![Learning curves](plots/curves_spacy_b10000.png)" in out.read_text()


def test_empty_and_unpaired_directories(tmp_path):
    out = tmp_path / "r.md"
    rep.main(["--runs-dir", str(tmp_path / "none"), "--out", str(out), "--no-plots"])
    assert "No complete runs found" in out.read_text()
    root = tmp_path / "runs"
    _write(root, _run("spacy", "badge", 0, 10_000, 0, 0))
    assert "No seed has both samplers complete" in rep.build_report(root, None)


def test_extra_sections(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    (root / "learning_curve_spacy.json").write_text(json.dumps({
        "config": {"seed": 0, "n_base": 50_000},
        "points": [{"labels": 1000, "train_loss": 1.0, "test_loss": 2.0, "test": {"ents_f": 0.5}, "dev_f": 0.5, "time_train_s": 3}]}))
    (root / "timing.json").write_text(json.dumps({
        "timings": [{"backbone": "spacy", "batch": 10000, "train_s": 1, "train_s_per_title": 0.001, "embed_s": 2, "pick_s": 3,
                     "eval_s": 4}],
        "projection": {"totals": {"cpu_hours": 5.0}}, "seeds": {"spacy": 20}}))
    text = "\n".join(rep.extra_sections(root))
    assert "Random-only learning curve (spacy" in text and "Timing and projected cost" in text
