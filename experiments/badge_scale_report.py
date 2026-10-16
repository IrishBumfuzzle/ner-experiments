#!/usr/bin/env python
"""Report for the BADGE-vs-random-at-scale study (design spec 5.2 item 12).

    ecommerce-ner experiment badge-scale-report [--runs-dir data_processed/scale/runs/main] \
        [--out docs/BADGE_SCALE_REPORT.md] [--plots-dir docs/badge_scale] [--no-plots]

Reads every complete ``<backbone>/b<batch>/<sampler>_seed<k>.json`` under ``--runs-dir`` (plus
``learning_curve_<backbone>.json`` and ``timing.json`` when present) and writes Markdown with, per
backbone and batch size:

* mean +- 95% CI learning curves (train loss, test loss, F1 vs labels), BADGE vs random;
* the per-seed BADGE-minus-random gap (area under the test-loss curve and under the F1 curve);
* seeds won by BADGE, and paired Wilcoxon tests (``study_stats.paired_wilcoxon``) on the area under
  BOTH the test-loss curve and the F1 curve: neither is promoted to the headline;
* the per-sub-category final-round F1 gap and which sub-categories each sampler picks.

Sign convention: for losses (lower is better) the gap is ``BADGE - random`` and negative favours BADGE;
for F1 it is ``BADGE - random`` and positive favours BADGE. Only seeds with BOTH samplers complete are
paired; the others are listed. The number of seeds is printed wherever a number appears.
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecommerce_ner.scale_study import auc  # noqa: E402
from ecommerce_ner.study_stats import mean_ci, paired_wilcoxon  # noqa: E402

SCALE = ROOT / "data_processed" / "scale"
BADGE_COLOR, RANDOM_COLOR = "#0072B2", "#E69F00"   # Okabe-Ito blue / orange: distinguishable in both themes and for CVD

#: metric name -> (getter on a curve entry, lower_is_better)
METRICS: Dict[str, Tuple[Callable[[Dict[str, Any]], float], bool]] = {
    "train_loss": (lambda c: c["train_loss"], True),
    "test_loss": (lambda c: c["test_loss"], True),
    "f1": (lambda c: c["test"]["ents_f"], False),
}


def load_scale_runs(runs_dir: Path) -> Tuple[List[Dict[str, Any]], int]:
    """(complete runs, number of incomplete / unreadable run files)."""
    runs, incomplete = [], 0
    for path in sorted(Path(runs_dir).glob("*/b*/*_seed*.json")):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            incomplete += 1
            continue
        if run.get("complete") and "curve" in run:
            runs.append(run)
        else:
            incomplete += 1
    return runs, incomplete


def cells(runs: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, int], Dict[int, Dict[str, Dict[str, Any]]]]:
    """{(backbone, batch): {seed: {sampler: run}}}."""
    out: Dict[Tuple[str, int], Dict[int, Dict[str, Dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        c = r["config"]
        out[(c["backbone"], c["batch"])][c["seed"]][c["sampler"]] = r
    return out


def paired_by_seed(by_seed: Dict[int, Dict[str, Dict[str, Any]]]) -> Tuple[Dict[int, Tuple[Dict, Dict]], List[int]]:
    """({seed: (badge_run, random_run)} for seeds with both complete, seeds missing a partner)."""
    pairs = {s: (v["badge"], v["random"]) for s, v in sorted(by_seed.items()) if "badge" in v and "random" in v}
    return pairs, sorted(s for s, v in by_seed.items() if not ("badge" in v and "random" in v))


def run_auc(run: Dict[str, Any], metric: str) -> float:
    get = METRICS[metric][0]
    return auc([c["labels"] for c in run["curve"]], [get(c) for c in run["curve"]])


def curve_stats(runs: Sequence[Dict[str, Any]], metric: str) -> Dict[str, List[Optional[float]]]:
    """Mean and 95% CI half-width per round over ``runs`` (same rounds in all)."""
    get = METRICS[metric][0]
    n = min(len(r["curve"]) for r in runs)
    stats = [mean_ci([get(r["curve"][i]) for r in runs]) for i in range(n)]
    return {"labels": [runs[0]["curve"][i]["labels"] for i in range(n)], "mean": [s[0] for s in stats],
            "ci95": [None if math.isnan(s[1]) else s[1] for s in stats]}


def gap_rows(pairs: Dict[int, Tuple[Dict, Dict]]) -> List[Dict[str, Any]]:
    """Per-seed BADGE minus random: AUC and final value of each metric."""
    rows = []
    for seed, (b, r) in pairs.items():
        row: Dict[str, Any] = {"seed": seed}
        for m, (get, _) in METRICS.items():
            row[f"auc_{m}"] = run_auc(b, m) - run_auc(r, m)
            row[f"final_{m}"] = get(b["curve"][-1]) - get(r["curve"][-1])
        rows.append(row)
    return rows


def seeds_won(rows: Sequence[Dict[str, Any]], key: str, metric: str) -> int:
    lower = METRICS[metric][1]
    return sum((row[key] < 0) if lower else (row[key] > 0) for row in rows)


def wilcoxon_rows(pairs: Dict[int, Tuple[Dict, Dict]]) -> Dict[str, Dict[str, float]]:
    """Paired Wilcoxon of BADGE vs random on the AUC of the test-loss curve and of the F1 curve."""
    out = {}
    for m in ("test_loss", "f1"):
        out[m] = paired_wilcoxon([run_auc(b, m) for b, _ in pairs.values()], [run_auc(r, m) for _, r in pairs.values()])
    return out


# Sub-category levels: (label, key in a round's test metrics, key in its "selected" summary).
LEVELS = {3: ("level 3", "per_category", "by_stratum"), 2: ("level 2", "per_category_l2", "by_stratum_l2")}


def subcategory_gap(pairs: Dict[int, Tuple[Dict, Dict]], level: int = 3) -> List[Dict[str, Any]]:
    """Final-round per-sub-category F1, BADGE minus random: mean and CI over seeds, sorted by gap."""
    key = LEVELS[level][1]
    per: Dict[str, List[float]] = defaultdict(list)
    for b, r in pairs.values():
        pb, pr = b["curve"][-1]["test"].get(key, {}), r["curve"][-1]["test"].get(key, {})
        for s in set(pb) & set(pr):
            per[s].append(pb[s]["f"] - pr[s]["f"])
    rows = []
    for s, v in per.items():
        mean, half, _ = mean_ci(v)
        rows.append({"subcategory": s, "gap": mean, "ci95": None if math.isnan(half) else half, "n_seeds": len(v),
                     "seeds_badge_better": sum(x > 0 for x in v)})
    return sorted(rows, key=lambda r: -r["gap"])


def picked_shares(runs: Sequence[Dict[str, Any]], level: int = 3) -> Dict[str, float]:
    """Share of each sub-category among all titles the runs picked (all rounds, all seeds)."""
    key = LEVELS[level][2]
    counts: Dict[str, int] = defaultdict(int)
    for r in runs:
        for c in r["curve"][1:]:
            for s, n in c["selected"].get(key, {}).items():
                counts[s] += n
    total = sum(counts.values()) or 1
    return {s: n / total for s, n in counts.items()}


def oversampling_rows(pairs: Dict[int, Tuple[Dict, Dict]], level: int = 3) -> List[Dict[str, Any]]:
    b = picked_shares([p[0] for p in pairs.values()], level)
    r = picked_shares([p[1] for p in pairs.values()], level)
    rows = [{"subcategory": s, "badge": b.get(s, 0.0), "random": r.get(s, 0.0),
             "ratio": (b.get(s, 0.0) / r[s]) if r.get(s) else None} for s in set(b) | set(r)]
    return sorted(rows, key=lambda x: -(x["ratio"] if x["ratio"] is not None else 1e9))


def mean_near_dup(runs: Sequence[Dict[str, Any]]) -> float:
    v = [c["selected"]["near_dup_rate"] for r in runs for c in r["curve"][1:] if "near_dup_rate" in c["selected"]]
    return sum(v) / len(v) if v else float("nan")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _f(x: Optional[float], digits: int = 4, signed: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def _pm(mean: float, half: Optional[float], digits: int = 4) -> str:
    return _f(mean, digits) if half is None else f"{mean:.{digits}f} ± {half:.{digits}f}"


def _plots(backbone: str, batch: int, pairs, plots_dir: Path) -> Dict[str, str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {}
    plots_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{backbone}_b{batch}"
    badge = [p[0] for p in pairs.values()]
    rand = [p[1] for p in pairs.values()]
    out = {}

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, (m, title) in zip(axes, (("train_loss", "train loss (eval mode)"), ("test_loss", "test loss"),
                                     ("f1", "test F1"))):
        for runs, name, color in ((rand, "random", RANDOM_COLOR), (badge, "BADGE", BADGE_COLOR)):
            st = curve_stats(runs, m)
            x = st["labels"]
            y = st["mean"]
            ax.plot(x, y, color=color, label=f"{name} (n={len(runs)} seeds)", lw=2)
            if all(c is not None for c in st["ci95"]):
                ax.fill_between(x, [a - c for a, c in zip(y, st["ci95"])], [a + c for a, c in zip(y, st["ci95"])],
                                color=color, alpha=0.2, lw=0)
        ax.set_title(title)
        ax.set_xlabel("labels")
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.suptitle(f"{backbone}, batch {batch}: mean ± 95% CI over seeds")
    p1 = plots_dir / f"curves_{tag}.png"
    fig.savefig(p1, dpi=130)
    plt.close(fig)
    out["curves"] = p1.name

    rows = gap_rows(pairs)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    for ax, (key, title, m) in zip(axes, (("auc_test_loss", "AUC test loss: BADGE - random (<0 favours BADGE)", "test_loss"),
                                          ("auc_f1", "AUC F1: BADGE - random (>0 favours BADGE)", "f1"))):
        vals = [r[key] for r in rows]
        ax.bar([str(r["seed"]) for r in rows], vals,
               color=[BADGE_COLOR if ((v < 0) if METRICS[m][1] else (v > 0)) else RANDOM_COLOR for v in vals])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("seed")
    p2 = plots_dir / f"seed_gap_{tag}.png"
    fig.savefig(p2, dpi=130)
    plt.close(fig)
    out["seed_gap"] = p2.name

    for level in (2, 3):
        sub = subcategory_gap(pairs, level)
        if not sub:
            continue
        fig, ax = plt.subplots(figsize=(8 if level == 3 else 7, 0.35 * len(sub) + 1.2), constrained_layout=True)
        ax.barh([s["subcategory"] for s in sub][::-1], [s["gap"] for s in sub][::-1],
                xerr=[s["ci95"] or 0 for s in sub][::-1], color=BADGE_COLOR)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"final F1, BADGE - random, per {LEVELS[level][0]} sub-category (n={len(pairs)} seeds)", fontsize=9)
        p3 = plots_dir / f"subcategory_gap_l{level}_{tag}.png"
        fig.savefig(p3, dpi=130)
        plt.close(fig)
        out[f"subcategory_gap_l{level}"] = p3.name
    return out


def cell_section(backbone: str, batch: int, by_seed, plots_dir: Optional[Path], plot_rel: str) -> List[str]:
    pairs, unpaired = paired_by_seed(by_seed)
    n = len(pairs)
    lines = [f"## {backbone}, batch {batch}", ""]
    if n == 0:
        return lines + [f"No seed has both samplers complete yet (seeds present: {sorted(by_seed)}).", ""]
    first = next(iter(pairs.values()))[0]["curve"]
    lines += [f"{n} paired seeds ({len(first) - 1} rounds, {first[0]['labels']} to {first[-1]['labels']} labels)."
              + (f" Seeds without both samplers (excluded): {unpaired}." if unpaired else ""), ""]
    if plots_dir is not None:
        pl = _plots(backbone, batch, pairs, plots_dir)
        for key, caption in (("curves", "Learning curves"), ("seed_gap", "Per-seed gap"),
                             ("subcategory_gap_l2", "Final-round per-sub-category F1 gap, level 2"),
                             ("subcategory_gap_l3", "Final-round per-sub-category F1 gap, level 3")):
            if key in pl:
                lines += [f"![{caption}]({plot_rel}/{pl[key]})", ""]
    rows = gap_rows(pairs)
    w = wilcoxon_rows(pairs)
    lines += [f"### Final round and area under the curve (n = {n} seeds)", "",
              "| Metric | random | BADGE | BADGE - random | seeds BADGE better | Wilcoxon p |", "|---|---|---|---|---|---|"]
    for m, label in (("test_loss", "test loss"), ("train_loss", "train loss"), ("f1", "F1")):
        fb = [METRICS[m][0](p[0]["curve"][-1]) for p in pairs.values()]
        fr = [METRICS[m][0](p[1]["curve"][-1]) for p in pairs.values()]
        mb, hb, _ = mean_ci(fb)
        mr, hr, _ = mean_ci(fr)
        won = seeds_won(rows, f"final_{m}", m)
        lines.append(f"| final {label} | {_pm(mr, None if math.isnan(hr) else hr)} | {_pm(mb, None if math.isnan(hb) else hb)}"
                     f" | {_f(mb - mr, signed=True)} | {won}/{n} | n/a |")
    for m, label in (("test_loss", "test loss"), ("f1", "F1")):
        ab = [run_auc(p[0], m) for p in pairs.values()]
        ar = [run_auc(p[1], m) for p in pairs.values()]
        mb, hb, _ = mean_ci(ab)
        mr, hr, _ = mean_ci(ar)
        won = seeds_won(rows, f"auc_{m}", m)
        lines.append(f"| AUC {label} | {_pm(mr, None if math.isnan(hr) else hr)} | {_pm(mb, None if math.isnan(hb) else hb)}"
                     f" | {_f(w[m]['mean_diff'], signed=True)} ± {_f(w[m]['ci95'])} | {won}/{n} | {_f(w[m]['p_value'], 3)} |")
    lines += ["", "Loss rows: lower is better. F1 rows: higher is better. The Wilcoxon test is two-sided, "
              "paired by seed, on the AUC rows. With fewer than 6 seeds p < 0.05 is unattainable.", ""]
    lines += ["### Per-seed gap, BADGE - random", "",
              "| Seed | AUC test loss | AUC F1 | final test loss | final F1 |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['seed']} | {_f(r['auc_test_loss'], 5, True)} | {_f(r['auc_f1'], 5, True)} | "
                     f"{_f(r['final_test_loss'], 5, True)} | {_f(r['final_f1'], 5, True)} |")
    lines.append("")
    for level in (2, 3):
        sub = subcategory_gap(pairs, level)
        if sub:
            lines += [f"### Final-round F1 gap per {LEVELS[level][0]} sub-category (BADGE - random, n = {n} seeds)", "",
                      "| Sub-category | gap | ± 95% CI | seeds BADGE better |", "|---|---|---|---|"]
            lines += [f"| {s['subcategory']} | {_f(s['gap'], 4, True)} | {_f(s['ci95'])} | {s['seeds_badge_better']}/{s['n_seeds']} |"
                      for s in sub]
            lines.append("")
    lines += [f"Mean near-duplicate rate of a pick (first 40 letters already labelled or earlier in the batch): "
              f"BADGE {_f(mean_near_dup([p[0] for p in pairs.values()]), 3)}, "
              f"random {_f(mean_near_dup([p[1] for p in pairs.values()]), 3)}.", ""]
    for level in (2, 3):
        over = oversampling_rows(pairs, level)
        if not over:
            continue
        lines += [f"### What each sampler picked, {LEVELS[level][0]} (share of picks over all rounds, n = {n} seeds)", "",
                  "| Sub-category | BADGE share | random share | BADGE / random |", "|---|---|---|---|"]
        lines += [f"| {o['subcategory']} | {o['badge']:.3f} | {o['random']:.3f} | {_f(o['ratio'], 2) if o['ratio'] is not None else 'n/a'} |"
                  for o in over]
        lines.append("")
    return lines


def extra_sections(runs_dir: Path) -> List[str]:
    lines: List[str] = []
    for lc in sorted(Path(runs_dir).glob("learning_curve_*.json")):
        res = json.loads(lc.read_text())
        backbone = lc.stem.replace("learning_curve_", "")
        lines += [f"## Random-only learning curve ({backbone}, seed {res['config']['seed']}, one seed)", "",
                  "| labels | train loss | test loss | test F1 | dev F1 | train time (s) |", "|---|---|---|---|---|---|"]
        for p in res["points"]:
            lines.append(f"| {p['labels']} | {_f(p['train_loss'])} | {_f(p['test_loss'])} | {_f(p['test']['ents_f'])} | "
                         f"{_f(p.get('dev_f'))} | {p['time_train_s']} |")
        lines += ["", f"Where the base set (n0 = {res['config']['n_base']}) sits on this curve shows how much headroom "
                  "is left for any sampler to use.", ""]
    timing = Path(runs_dir) / "timing.json"
    if timing.exists():
        res = json.loads(timing.read_text())
        lines += ["## Timing and projected cost", "", "| backbone | batch | train s | s/title | embed s | pick s | eval s |",
                  "|---|---|---|---|---|---|---|"]
        for t in res["timings"]:
            lines.append(f"| {t['backbone']} | {t['batch']} | {t['train_s']} | {t['train_s_per_title']:.4f} | "
                         f"{t['embed_s']} | {t['pick_s']} | {t['eval_s']} |")
        lines += ["", f"Projected totals {res['projection']['totals']} for seeds {res['seeds']}.", ""]
    return lines


def build_report(runs_dir: Path, plots_dir: Optional[Path], plot_rel: str = "badge_scale") -> str:
    runs, incomplete = load_scale_runs(runs_dir)
    lines = ["# BADGE vs random at scale: results", "",
             "Generated by `experiments/badge_scale_report.py`. Annotator for every label: Qwen3.5-9B. Absolute loss and "
             "F1 are against those labels; BADGE and random of one seed share the base set, base model, test set, "
             "dev set and recipe.", "",
             f"{len(runs)} complete runs read from `{runs_dir}`" + (f"; {incomplete} incomplete or unreadable run "
                                                                   f"file(s) skipped" if incomplete else "") + ".", ""]
    grid = cells(runs)
    if not grid:
        return "\n".join(lines + ["No complete runs found.", ""])
    lines += ["## Overview", "", "| backbone | batch | paired seeds | AUC test loss gap (BADGE - random) | AUC F1 gap | "
              "seeds better (loss / F1) |", "|---|---|---|---|---|---|"]
    for (backbone, batch), by_seed in sorted(grid.items()):
        pairs, _ = paired_by_seed(by_seed)
        if not pairs:
            lines.append(f"| {backbone} | {batch} | 0 | n/a | n/a | n/a |")
            continue
        rows = gap_rows(pairs)
        w = wilcoxon_rows(pairs)
        lines.append(f"| {backbone} | {batch} | {len(pairs)} | {_f(w['test_loss']['mean_diff'], 5, True)} "
                     f"(p={_f(w['test_loss']['p_value'], 3)}) | {_f(w['f1']['mean_diff'], 5, True)} "
                     f"(p={_f(w['f1']['p_value'], 3)}) | {seeds_won(rows, 'auc_test_loss', 'test_loss')}/{len(pairs)} / "
                     f"{seeds_won(rows, 'auc_f1', 'f1')}/{len(pairs)} |")
    lines.append("")
    for (backbone, batch), by_seed in sorted(grid.items()):
        lines += cell_section(backbone, batch, by_seed, plots_dir, plot_rel)
    return "\n".join(lines + extra_sections(runs_dir))


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(SCALE / "runs" / "main"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "BADGE_SCALE_REPORT.md"))
    ap.add_argument("--plots-dir", default=str(ROOT / "docs" / "badge_scale"))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    plots_dir = None if args.no_plots else Path(args.plots_dir)
    rel = os.path.relpath(plots_dir, out.parent) if plots_dir else ""
    text = build_report(Path(args.runs_dir), plots_dir, rel)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
