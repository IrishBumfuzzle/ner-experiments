#!/usr/bin/env python
"""Level 2 protocol step: equal-budget hyperparameter tuning on separate seeds.

Every Level-2 arm that has hyperparameters gets a grid of exactly G configs
(the same G for every tunable arm, default 4; the current / theory default is
always config 0). Each config runs through the simulated-annotator harness
(``ecommerce_ner/simulation.py``) on *tuning* seeds (default 100, 101, 102 --
never the evaluation seeds 0-19) with the same protocol as the evaluation
runs (B, rounds, replay mix, retraining recipe). Configs are scored by the
mean over tuning seeds of the normalised area under the **gold-dev** F1 vs
labels curve (``curve[i]["dev_f"]``, already recorded per round by
``run_simulation``); gold test is never used to choose. The chosen configs go
to ``data_processed/experiments/level2/tuned.json``, which
``level2_samplers.py --tuned`` loads.

    # full tuning (5 tunable arms x 4 configs x 3 seeds = 60 runs; ~43k CPU-s
    # at rr0.8, i.e. ~2-2.5 h at 6 workers -- see estimate_cpu_seconds)
    python experiments/tune_level2.py --workers 6

    # rebuild tuned.json from the run files only
    python experiments/tune_level2.py --summarize-only

    # then evaluate the tuned arms on the evaluation seeds
    python experiments/level2_samplers.py --tuned --seeds 0 1 2 3 4 5

Runs are one JSON per (arm, config, seed) under ``<out-dir>/<tag>/`` and are
skipped when they exist, so an interrupted sweep resumes.

Untuned arms (no real knob) are listed in ``tuned.json`` with the reason:
random, uncertainty, badge, badge-kmeanspp, committee, coreset.
"""

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

# One BLAS / OpenMP thread per worker: the parallelism is across runs.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import level2_samplers as l2  # noqa: E402  (experiments/ is a script dir, not a package)

logger = logging.getLogger("tune_level2")

DEFAULT_TUNING_SEEDS = [100, 101, 102]
EVALUATION_SEEDS = range(0, 20)   # reserved for the comparison runs; tuning refuses them
DEFAULT_GRID_SIZE = 4
# SimulationConfig fields that define the protocol; runs that differ on any are not scored together.
PROTOCOL_KEYS = ("replay_ratio", "budget", "n_rounds", "n_seed", "retrain_epochs", "start_epochs",
                 "recipe", "swap_gate", "pool_subsample", "beam_width")

# Ordered candidate lists per tunable arm. Index 0 is the current default
# (the value the code uses when the kwarg is absent); ``--grid-size G`` takes
# the first G of every list, so all tunable arms get the same tuning budget.
# Arm name -> (strategy, candidates).
GRIDS: Dict[str, Dict[str, Any]] = {
    # Online LTR (Chaudhuri & Tewari 2017, Alg. 2): step-size scale eta0
    # (theory default 0.01 barely moves w in a study's ~200 rounds),
    # exploration gamma0 and the surrogate loss.
    "ltr": {"strategy": "ltr", "candidates": [
        {"eta0": 0.01, "gamma0": 0.1, "surrogate": "squared"},
        {"eta0": 0.1, "gamma0": 0.1, "surrogate": "squared"},
        {"eta0": 1.0, "gamma0": 0.1, "surrogate": "squared"},
        {"eta0": 0.1, "gamma0": 0.1, "surrogate": "kl"},
        {"eta0": 0.1, "gamma0": 0.3, "surrogate": "squared"},
        {"eta0": 1.0, "gamma0": 0.3, "surrogate": "squared"},
    ]},
    # Zhdanov (2019) pre-filter factor beta: top beta x B most uncertain go
    # to K-Means (K = B).
    "uncertainty-cluster": {"strategy": "uncertainty-cluster", "candidates": [
        {"top_factor": 20}, {"top_factor": 5}, {"top_factor": 10}, {"top_factor": 40},
        {"top_factor": 3}, {"top_factor": 80},
    ]},
    # Original hybrid: uncertainty vs centroid-distance diversity weights.
    "hybrid": {"strategy": "hybrid", "candidates": [
        {"uncertainty_weight": 0.6, "diversity_weight": 0.4},
        {"uncertainty_weight": 0.8, "diversity_weight": 0.2},
        {"uncertainty_weight": 0.4, "diversity_weight": 0.6},
        {"uncertainty_weight": 1.0, "diversity_weight": 0.0},
        {"uncertainty_weight": 0.2, "diversity_weight": 0.8},
        {"uncertainty_weight": 0.0, "diversity_weight": 1.0},
    ]},
    # Beam width of the top-1 / top-2 beam margin (sample_candidates default 8).
    "margin": {"strategy": "margin", "candidates": [
        {"beam_width": 8}, {"beam_width": 4}, {"beam_width": 16}, {"beam_width": 2},
        {"beam_width": 12}, {"beam_width": 32},
    ]},
    # Neyman: within-stratum ranking x stratum-spread estimate S_h.
    "neyman": {"strategy": "neyman", "candidates": [
        {"within": "uncertainty", "spread": "bernoulli"},
        {"within": "uncertainty-cluster", "spread": "bernoulli"},
        {"within": "uncertainty", "spread": "std"},
        {"within": "uncertainty-cluster", "spread": "std"},
        {"within": "uncertainty", "spread": "bernoulli", "min_stratum_size": 50},
        {"within": "uncertainty", "spread": "bernoulli", "min_stratum_size": 10},
    ]},
}

UNTUNED: Dict[str, str] = {
    "random": "no hyperparameters",
    "uncertainty": "top-B by doubt; its only weight (mandatory_weight=0.2) is part of the shared doubt score "
                   "used by every doubt-based arm, so it is held fixed",
    "badge": "no knob: K-Means with k = B, farthest point per cluster",
    "badge-kmeanspp": "no knob: k-means++ seeding on gradient embeddings (faithful BADGE)",
    "committee": "no knob: two checkpoints, 1 - entity F1 disagreement",
    "coreset": "no knob: greedy k-center from the labelled set",
}


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------


def grid_for(arm: str, grid_size: int = DEFAULT_GRID_SIZE,
             grids: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """The first ``grid_size`` configs of an arm (config 0 = current default)."""
    grids = grids or GRIDS
    if arm not in grids:
        raise KeyError(f"Arm {arm!r} has no tuning grid (tunable: {sorted(grids)}; untuned: {sorted(UNTUNED)})")
    cands = grids[arm]["candidates"]
    if grid_size < 1 or grid_size > len(cands):
        raise ValueError(f"grid size {grid_size} not available for {arm!r} ({len(cands)} candidates); "
                         "every tunable arm must get the same G")
    return [dict(c) for c in cands[:grid_size]]


def config_slug(kwargs: Dict[str, Any]) -> str:
    """Stable, file-name-safe id of a config, e.g. ``eta0-0.1_gamma0-0.1_surrogate-squared``."""
    if not kwargs:
        return "default"
    return "_".join(f"{k}-{kwargs[k]}" for k in sorted(kwargs))


def run_path(out_dir: Path, arm: str, slug: str, rr: float, budget: int, seed: int) -> Path:
    return Path(out_dir) / f"{arm}__{slug}__rr{rr}__B{budget}__seed{seed}.json"


def check_tuning_seeds(seeds: Sequence[int]) -> None:
    bad = sorted(set(seeds) & set(EVALUATION_SEEDS))
    if bad:
        raise ValueError(f"Tuning seeds {bad} overlap the evaluation seeds {EVALUATION_SEEDS}; use e.g. 100 101 102")


def dev_auc(run: Dict[str, Any]) -> float:
    """Normalised area under the gold-dev F1 vs labels curve of one run."""
    from ecommerce_ner.simulation import _learning_curve_auc
    xs = [c["labels"] for c in run["curve"]]
    ys = [c["dev_f"] for c in run["curve"]]
    return float(_learning_curve_auc(xs, ys))


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def select_configs(runs: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]], grids: Dict[str, List[Dict[str, Any]]],
                   seeds: Sequence[int]) -> Dict[str, Dict[str, Any]]:
    """Score each config by mean dev AUC over the tuning seeds and pick the best.

    Args:
        runs:  arm -> config slug -> seed -> run JSON.
        grids: arm -> the G configs that were tuned (config 0 = default).
        seeds: the tuning seeds every config must have run on.

    Returns arm -> {"configs": [...per-config scores...], "chosen": kwargs | None,
    "chosen_index", "complete"}. A config is eligible only when it ran on all
    seeds; an arm with an incomplete config gets ``chosen = None``. Ties go to
    the earlier config (the default first).
    """
    import numpy as np

    out: Dict[str, Dict[str, Any]] = {}
    for arm, grid in grids.items():
        rows = []
        default_by_seed: Dict[int, float] = {}
        for i, kw in enumerate(grid):
            slug = config_slug(kw)
            by_seed = runs.get(arm, {}).get(slug, {})
            per_seed = {s: round(dev_auc(by_seed[s]), 4) for s in seeds if s in by_seed}
            if i == 0:
                default_by_seed = per_seed
            vals = list(per_seed.values())
            row = {"index": i, "id": slug, "config": kw, "n_seeds": len(vals),
                   "dev_auc_by_seed": {str(s): v for s, v in per_seed.items()},
                   "mean_dev_auc": round(float(np.mean(vals)), 4) if vals else None,
                   "seed_std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
                   "final_dev_f": round(float(np.mean([by_seed[s]["curve"][-1]["dev_f"] for s in per_seed])), 4)
                   if vals else None}
            common = [s for s in per_seed if s in default_by_seed]
            row["delta_vs_default"] = (round(float(np.mean([per_seed[s] - default_by_seed[s] for s in common])), 4)
                                       if common else None)
            rows.append(row)
        complete = all(r["n_seeds"] == len(seeds) for r in rows)
        best = None
        if complete:
            best = max(rows, key=lambda r: (r["mean_dev_auc"], -r["index"]))
        out[arm] = {"configs": rows, "complete": complete,
                    "chosen": dict(best["config"]) if best else None,
                    "chosen_index": best["index"] if best else None,
                    "chosen_id": best["id"] if best else None}
    return out


def protocol_mismatch(run: Dict[str, Any], protocol: Optional[Dict[str, Any]]) -> List[str]:
    """Protocol keys on which a run's ``config`` differs from ``protocol`` (empty = same protocol)."""
    if not protocol:
        return []
    cfg = run.get("config", {})
    return [k for k in PROTOCOL_KEYS if k in protocol and cfg.get(k) != protocol[k]]


def collect_runs(out_dir: Path, protocol: Optional[Dict[str, Any]] = None,
                 skipped: Optional[List[str]] = None) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    """arm -> config slug -> seed -> run, from the per-run JSONs in ``out_dir``.

    With ``protocol``, runs whose config differs from it on any of
    ``PROTOCOL_KEYS`` (e.g. left over from an earlier invocation into the same
    tag with another --budget or --rounds) are left out, so the selection only
    scores runs of one protocol. Their arm/config/seed ids are appended to
    ``skipped`` when given.
    """
    from ecommerce_ner.study_stats import load_runs
    runs: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    n_skipped = 0
    for r in load_runs(out_dir):
        t = r.get("tuning")
        if not t:
            continue
        bad = protocol_mismatch(r, protocol)
        if bad:
            n_skipped += 1
            if skipped is not None:
                skipped.append(f"{t['arm']}@{t['config_id']} seed={r['config'].get('seed')} ({', '.join(bad)})")
            continue
        runs.setdefault(t["arm"], {}).setdefault(t["config_id"], {})[int(r["config"]["seed"])] = r
    if n_skipped:
        logger.warning("%d run file(s) in %s use a different protocol and were not scored", n_skipped, out_dir)
    return runs


def build_tuned(out_dir: Path, arms: Sequence[str], grid_size: int, seeds: Sequence[int],
                protocol: Dict[str, Any], tuned_path: Optional[Path] = None) -> Dict[str, Any]:
    """Score the runs in ``out_dir`` and write ``tuned.json``."""
    grids = {a: grid_for(a, grid_size) for a in arms}
    skipped: List[str] = []
    selection = select_configs(collect_runs(out_dir, protocol, skipped), grids, seeds)
    tuned = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selection_metric": "mean over tuning seeds of the normalised AUC of gold-DEV F1 vs labels "
                            "(gold dev is also the early-stopping set; gold test is never used)",
        "grid_size": grid_size,
        "tuning_seeds": list(seeds),
        "protocol": protocol,
        "runs_dir": str(out_dir),
        "grid": {a: {"strategy": GRIDS[a]["strategy"], "configs": grids[a]} for a in arms},
        "scores": {a: s["configs"] for a, s in selection.items()},
        "chosen": {a: s["chosen"] for a, s in selection.items() if s["chosen"] is not None},
        "chosen_index": {a: s["chosen_index"] for a, s in selection.items() if s["chosen"] is not None},
        "incomplete": sorted(a for a, s in selection.items() if not s["complete"]),
        "untuned": dict(UNTUNED),
        "skipped_other_protocol": skipped,
    }
    tuned_path = Path(tuned_path) if tuned_path else Path(out_dir).parent / "tuned.json"
    tuned_path.parent.mkdir(parents=True, exist_ok=True)
    tuned_path.write_text(json.dumps(tuned, indent=2), encoding="utf-8")
    return tuned


def print_tuned(tuned: Dict[str, Any]) -> None:
    for arm, rows in tuned["scores"].items():
        chosen = tuned["chosen_index"].get(arm)
        print(f"\n{arm}  (chosen: {'config ' + str(chosen) if chosen is not None else 'INCOMPLETE'})")
        for r in rows:
            mark = "*" if r["index"] == chosen else " "
            m = "   n/a" if r["mean_dev_auc"] is None else f"{r['mean_dev_auc']:.4f}"
            d = "" if r["delta_vs_default"] is None else f"  d={r['delta_vs_default']:+.4f}"
            print(f"  {mark} [{r['index']}] {r['id']:<55} dev AUC {m} (n={r['n_seeds']}){d}")
    print(f"\nuntuned: {', '.join(tuned['untuned'])}")
    if tuned.get("skipped_other_protocol"):
        print(f"WARNING: {len(tuned['skipped_other_protocol'])} run file(s) with another protocol were not scored")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

# Mean serial wall time (s) of one B=50, 8-round, rr0.8 run per arm, from
# level2/main (random 432 s, margin@beam8 1121 s at rr0.8; the other arms
# measured at rr0.25 plus the ~+190 s that rr0.8 adds to random). Beam
# width scales the margin cost roughly linearly above 4.
RUN_SECONDS_RR08 = {"ltr": 620, "uncertainty-cluster": 620, "hybrid": 600, "neyman": 620, "margin": 1121}


def estimate_cpu_seconds(jobs: Sequence[tuple]) -> float:
    """Rough serial CPU-seconds of a job list (see ``RUN_SECONDS_RR08``)."""
    total = 0.0
    for cfg, _, tuning in jobs:
        sec = RUN_SECONDS_RR08.get(tuning["arm"], 600)
        if tuning["arm"] == "margin":
            sec *= max(0.8, 0.5 + 0.5 * cfg["strategy_kwargs"].get("beam_width", 8) / 8)
        total += sec * (cfg["budget"] * cfg["n_rounds"]) / 400 if cfg["pool_subsample"] is None else sec * 0.3
    return total


def build_jobs(grids: Dict[str, List[Dict[str, Any]]], seeds: Sequence[int], runs_dir: Path,
               protocol: Dict[str, Any]) -> List[tuple]:
    """(SimulationConfig dict, run path, tuning ids) for every run still to do.

    A run file that exists is skipped only when it was made under the same
    protocol; otherwise (an earlier invocation into this tag with e.g. other
    --rounds) it is re-run and overwritten, with a warning.
    """
    jobs = []
    for arm, grid in grids.items():
        strategy = GRIDS[arm]["strategy"]
        for i, kw in enumerate(grid):
            slug = config_slug(kw)
            for s in seeds:
                path = run_path(runs_dir, arm, slug, protocol["replay_ratio"], protocol["budget"], s)
                if path.exists():
                    try:
                        bad = protocol_mismatch(json.loads(path.read_text(encoding="utf-8")), protocol)
                    except (json.JSONDecodeError, OSError):
                        bad = ["unreadable"]
                    if not bad:
                        continue
                    logger.warning("%s was made under another protocol (%s); re-running it", path.name, bad)
                cfg = dict(strategy=strategy, label=f"{arm}@{slug}", seed=s, n_seed=protocol["n_seed"],
                           budget=protocol["budget"], n_rounds=protocol["n_rounds"],
                           replay_ratio=protocol["replay_ratio"], retrain_epochs=protocol["retrain_epochs"],
                           start_epochs=protocol["start_epochs"], recipe=protocol["recipe"],
                           swap_gate=protocol["swap_gate"], pool_subsample=protocol["pool_subsample"],
                           beam_width=protocol["beam_width"], strategy_kwargs=dict(kw))
                jobs.append((cfg, path, {"arm": arm, "config_index": i, "config_id": slug, "config": kw}))
    return jobs


def _run(cfg_dict: Dict[str, Any], cache_dir: str, out_path: str, tuning: Dict[str, Any]):
    """One (arm, config, seed) simulation; tags the run JSON with its tuning ids and dev AUC."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("ecommerce_ner.simulation").setLevel(logging.INFO)
    from ecommerce_ner.simulation import GoldData, SimulationConfig, run_simulation
    cfg = SimulationConfig(**cfg_dict)
    tmp = Path(out_path).with_suffix(".partial")
    res = run_simulation(cfg, GoldData.load(), Path(cache_dir), None)
    res["tuning"] = dict(tuning)
    res["auc_dev_f"] = round(dev_auc(res), 4)
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)  # a run file only appears once complete
    return tuning["arm"], tuning["config_id"], cfg.seed, res["auc_dev_f"], res["wall_time_s"]


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="tune", help="runs subdirectory of --out-dir")
    p.add_argument("--out-dir", default=str(ROOT / "data_processed" / "experiments" / "level2"))
    p.add_argument("--tuned-path", default=None, help="where to write tuned.json (default <out-dir>/tuned.json)")
    p.add_argument("--cache-dir", default=str(ROOT / "data_processed" / "experiments" / "start_models"))
    p.add_argument("--arms", nargs="+", default=list(GRIDS), help=f"tunable arms (default: {' '.join(GRIDS)})")
    p.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE, help="G configs per tunable arm")
    p.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_TUNING_SEEDS)
    # Protocol: must match the evaluation runs (level2_samplers.py defaults).
    p.add_argument("--replay-ratio", type=float, default=0.8)
    p.add_argument("--budget", type=int, default=50)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--n-seed", type=int, default=100)
    p.add_argument("--retrain-epochs", type=int, default=8)
    p.add_argument("--start-epochs", type=int, default=15)
    p.add_argument("--recipe", choices=["incremental", "scratch"], default="incremental")
    p.add_argument("--swap-gate", action="store_true")
    p.add_argument("--pool-subsample", type=int, default=None)
    p.add_argument("--beam-width", type=int, default=4, help="beam width of the doubt scoring (shared protocol)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true", help="list the runs to do and exit")
    p.add_argument("--summarize-only", action="store_true", help="rebuild tuned.json from existing run files")
    args = p.parse_args(argv)

    check_tuning_seeds(args.seeds)
    unknown = [a for a in args.arms if a not in GRIDS]
    if unknown:
        p.error(f"no tuning grid for {unknown}; tunable: {list(GRIDS)}; untuned: {list(UNTUNED)}")
    grids = {a: grid_for(a, args.grid_size) for a in args.arms}

    runs_dir = Path(args.out_dir) / args.tag
    if not args.dry_run:
        runs_dir.mkdir(parents=True, exist_ok=True)
    protocol = {"replay_ratio": args.replay_ratio, "budget": args.budget, "n_rounds": args.rounds,
                "n_seed": args.n_seed, "retrain_epochs": args.retrain_epochs, "start_epochs": args.start_epochs,
                "recipe": args.recipe, "swap_gate": args.swap_gate, "pool_subsample": args.pool_subsample,
                "beam_width": args.beam_width}
    tuned_path = Path(args.tuned_path) if args.tuned_path else Path(args.out_dir) / "tuned.json"

    if not args.summarize_only:
        jobs = build_jobs(grids, args.seeds, runs_dir, protocol)
        print(f"{len(jobs)} tuning runs to do ({len(grids)} arms x G={args.grid_size} x {len(args.seeds)} seeds, "
              f"{args.workers} workers) -> {runs_dir}")
        est = estimate_cpu_seconds(jobs)
        print(f"estimated {est:.0f} CPU-s (~{est / max(1, args.workers) / 3600:.1f} h at {args.workers} workers, "
              f"B=50 / 8 rounds / rr0.8 timings; scale with budget x rounds)")
        if args.dry_run:
            for cfg, path, _ in jobs:
                print(f"  {path.name}")
            return
        (runs_dir / "protocol.json").write_text(json.dumps(
            {**vars(args), "grids": grids, "untuned": UNTUNED}, indent=2))

        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pre = [pool.submit(l2._pretrain, s, args.n_seed, args.cache_dir, False, args.start_epochs)
                   for s in sorted({j[0]["seed"] for j in jobs})]
            for f in as_completed(pre):
                print(f"  start model ready for seed {f.result()}  ({time.time() - t0:.0f}s)", flush=True)
            futs = {pool.submit(_run, cfg, args.cache_dir, str(path), tuning): cfg for cfg, path, tuning in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                cfg = futs[f]
                try:
                    arm, slug, seed, auc, wall = f.result()
                    print(f"  [{i}/{len(jobs)}] {arm} {slug} seed={seed}: dev AUC={auc:.4f} "
                          f"({wall:.0f}s, elapsed {time.time() - t0:.0f}s)", flush=True)
                except Exception as exc:  # keep the sweep going; retried on the next invocation
                    print(f"  [{i}/{len(jobs)}] FAILED {cfg['label']} seed={cfg['seed']}: {exc!r}", flush=True)

    tuned = build_tuned(runs_dir, list(grids), args.grid_size, args.seeds, protocol, tuned_path)
    print_tuned(tuned)
    print(f"\nwrote {tuned_path}")


if __name__ == "__main__":
    main()
