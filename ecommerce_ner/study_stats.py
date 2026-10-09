"""Statistics for the comparison study: CIs, paired tests, summary tables.

Protocol (research plan): paired Wilcoxon signed-rank tests across seeds with
95% confidence intervals. Runs of different arms with the same seed share the
seed set and start model, so arm-vs-arm comparisons are paired by seed.
"""

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np


def mean_ci(values: Sequence[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    """(mean, half-width of the t-based CI, sample std)."""
    from scipy import stats
    x = np.asarray([v for v in values if v is not None and not math.isnan(v)], float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    if x.size == 1:
        return float(x[0]), float("nan"), 0.0
    sd = float(x.std(ddof=1))
    half = float(stats.t.ppf(0.5 + confidence / 2, x.size - 1) * sd / math.sqrt(x.size))
    return float(x.mean()), half, sd


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank test of paired samples a vs b.

    Returns the mean difference, its 95% CI and the p-value (nan when fewer
    than 2 non-zero differences). With 5 seeds the smallest attainable
    two-sided p is 0.0625, so 5 seeds can never reach p < 0.05 -- report the
    CI alongside, or use >= 6 seeds.
    """
    from scipy import stats
    d = np.asarray(a, float) - np.asarray(b, float)
    mean, half, _ = mean_ci(d)
    nz = d[np.abs(d) > 1e-12]
    p = float("nan")
    if nz.size >= 2:
        p = float(stats.wilcoxon(nz, alternative="two-sided").pvalue)
    return {"mean_diff": mean, "ci95": half, "p_value": p, "n_pairs": int(d.size)}


def load_runs(directory: Union[str, Path], pattern: str = "*.json") -> List[Dict[str, Any]]:
    runs = []
    for path in sorted(Path(directory).glob(pattern)):
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(run, dict) and "curve" in run and "config" in run:  # skip protocol / summary files
            runs.append(run)
    return runs


Metric = Callable[[Dict[str, Any]], float]

METRICS: Dict[str, Metric] = {
    "final_f": lambda r: r["final_test_f"],
    "auc_f": lambda r: r["auc_f"],
    "final_macro_f": lambda r: r["final_macro_f"],
    "auc_macro_f": lambda r: r["auc_macro_f"],
    "category_f_std": lambda r: r["final_category_f_std"],
    "demand_weighted_f": lambda r: r["curve"][-1]["test"]["demand_weighted_f"],
    "wall_time_s": lambda r: r["wall_time_s"],
}


def group_key(run: Dict[str, Any]) -> Tuple[str, float, int]:
    c = run["config"]
    return (run["arm"], c["replay_ratio"], c["budget"])


def summarize(runs: Sequence[Dict[str, Any]], reference_arm: str = "random",
              metrics: Sequence[str] = ("final_f", "auc_f", "final_macro_f", "category_f_std",
                                        "demand_weighted_f", "wall_time_s")) -> List[Dict[str, Any]]:
    """One row per (arm, replay_ratio, budget): mean / CI / seed-std per metric,
    plus paired Wilcoxon vs ``reference_arm`` at the same (replay, budget)."""
    groups: Dict[Tuple, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for r in runs:
        groups[group_key(r)][r["config"]["seed"]] = r
    rows = []
    for key in sorted(groups, key=lambda k: (str(k[1]), str(k[2]), k[0])):
        by_seed = groups[key]
        row: Dict[str, Any] = {"arm": key[0], "replay_ratio": key[1], "budget": key[2], "n_seeds": len(by_seed)}
        for m in metrics:
            vals = [METRICS[m](r) for r in by_seed.values()]
            mean, half, sd = mean_ci(vals)
            row[m] = {"mean": round(mean, 4), "ci95": round(half, 4) if not math.isnan(half) else None,
                      "seed_std": round(sd, 4)}
        ref = groups.get((reference_arm, key[1], key[2]))
        if ref and key[0] != reference_arm:
            common = sorted(set(by_seed) & set(ref))
            for m in ("final_f", "auc_f"):
                if common:
                    row[f"vs_{reference_arm}_{m}"] = paired_wilcoxon(
                        [METRICS[m](by_seed[s]) for s in common], [METRICS[m](ref[s]) for s in common])
        rows.append(row)
    return rows


def _fmt(cell: Dict[str, Any]) -> str:
    if cell["ci95"] is None:
        return f"{cell['mean']:.4f}"
    return f"{cell['mean']:.4f} ± {cell['ci95']:.4f}"


def markdown_table(rows: Sequence[Dict[str, Any]], reference_arm: str = "random") -> str:
    head = ("| Arm | Replay (old share) | B | Seeds | Final F1 | AUC F1 | Macro F1 | Cat. F1 std | "
            f"Demand-wt F1 | Δ AUC vs {reference_arm} (p) | Time (s) |")
    lines = [head, "|" + "|".join(["---"] * 11) + "|"]
    for r in rows:
        vs = r.get(f"vs_{reference_arm}_auc_f")
        vs_s = "—" if not vs else (f"{vs['mean_diff']:+.4f} (p={vs['p_value']:.3f})"
                                    if not math.isnan(vs["p_value"]) else f"{vs['mean_diff']:+.4f}")
        lines.append(
            f"| {r['arm']} | {r['replay_ratio']} | {r['budget']} | {r['n_seeds']} | {_fmt(r['final_f'])} | "
            f"{_fmt(r['auc_f'])} | {_fmt(r['final_macro_f'])} | {_fmt(r['category_f_std'])} | "
            f"{_fmt(r['demand_weighted_f'])} | {vs_s} | {r['wall_time_s']['mean']:.0f} |")
    return "\n".join(lines)


def learning_curves(runs: Sequence[Dict[str, Any]], metric: str = "ents_f") -> Dict[str, Dict[str, List[float]]]:
    """Mean and CI of a test metric per round, per (arm, replay, budget) group."""
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in runs:
        a, rr, b = group_key(r)
        groups[f"{a} | rr={rr} | B={b}"].append(r)
    out = {}
    for name, rs in groups.items():
        n = min(len(r["curve"]) for r in rs)
        labels = [rs[0]["curve"][i]["labels"] for i in range(n)]
        stats_ = [mean_ci([r["curve"][i]["test"][metric] for r in rs]) for i in range(n)]
        out[name] = {"labels": labels, "mean": [round(s[0], 4) for s in stats_],
                     "ci95": [None if math.isnan(s[1]) else round(s[1], 4) for s in stats_]}
    return out
