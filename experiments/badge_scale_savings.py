"""Labels saved by BADGE, with a seed-bootstrap 95% CI.

For each BADGE round (labels n_k, mean test F1 b_k over seeds) find the label count at which random's mean F1 curve
first reaches b_k (linear interpolation on the running maximum of the random curve, so a noisy dip cannot make
random "reach" a value twice). Saved labels = that count - n_k (negative: random is ahead). A BADGE F1 above the
best random F1 is censored (random never gets there within the grid) and reported as such.
Seeds are resampled with replacement as pairs (BADGE and random of the same seed share the base model).

    python experiments/badge_scale_savings.py data_processed/scale/runs/main data_processed/scale/runs/smallbase
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_cells(runs_dir: Path):
    cells = defaultdict(lambda: defaultdict(dict))
    for f in runs_dir.glob("*/b*/*_seed*.json"):
        d = json.loads(f.read_text())
        if not d.get("complete"):
            continue
        backbone, batch = f.parent.parent.name, int(f.parent.name[1:])
        arm, seed = f.stem.split("_seed")
        cells[(backbone, batch)][int(seed)][arm] = d
    out = {}
    for key, by_seed in cells.items():
        pairs = [v for _, v in sorted(by_seed.items()) if "badge" in v and "random" in v]
        if not pairs:
            continue
        labels = np.array([c["labels"] for c in pairs[0]["random"]["curve"]], float)
        f1 = lambda arm: np.array([[c["test"]["ents_f"] for c in p[arm]["curve"]] for p in pairs])
        out[key] = (labels, f1("badge"), f1("random"))
    return out


def savings(labels, badge_mean, random_mean):
    env = np.maximum.accumulate(random_mean)
    res = []
    for k in range(1, len(labels)):
        b = badge_mean[k]
        if b > env[-1]:
            res.append(np.nan)  # censored: random never reaches it
            continue
        j = int(np.argmax(env >= b))
        if j == 0:
            n_eq = labels[0]
        else:
            lo, hi = env[j - 1], env[j]
            n_eq = labels[j - 1] + (labels[j] - labels[j - 1]) * ((b - lo) / (hi - lo) if hi > lo else 1.0)
        res.append(n_eq - labels[k])
    return np.array(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_dirs", nargs="+", type=Path)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    report = {}
    for runs_dir in args.runs_dirs:
        for (backbone, batch), (labels, B, R) in sorted(load_cells(runs_dir).items()):
            n = len(B)
            point = savings(labels, B.mean(0), R.mean(0))
            boots = np.array([savings(labels, B[i].mean(0), R[i].mean(0))
                              for i in (rng.integers(0, n, n) for _ in range(args.boot))])
            added = labels[1:] - labels[0]
            share = np.nanmean(boots / added, axis=1)
            name = f"{runs_dir.name}/{backbone}/b{batch}"
            print(f"\n{name}  ({n} paired seeds)")
            print(f"{'labels':>8} {'saved':>8} {'95% CI':>18} {'censored':>9}")
            rows = []
            for k in range(len(point)):
                col = boots[:, k]
                lo, hi = np.nanpercentile(col, [2.5, 97.5]) if np.isfinite(col).any() else (np.nan, np.nan)
                cens = float(np.isnan(col).mean())
                print(f"{int(labels[k + 1]):>8} {point[k]:>8.0f} [{lo:>7.0f}, {hi:>7.0f}] {cens:>8.0%}")
                rows.append(dict(labels=int(labels[k + 1]), saved=float(point[k]), ci=[float(lo), float(hi)], censored=cens))
            s_lo, s_hi = np.nanpercentile(share, [2.5, 97.5])
            s_pt = float(np.nanmean(point / added))
            print(f"mean share of added labels saved: {s_pt:.1%} [{s_lo:.1%}, {s_hi:.1%}]")
            report[name] = dict(seeds=n, rounds=rows, share=s_pt, share_ci=[float(s_lo), float(s_hi)])
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
