#!/usr/bin/env python
"""Level-1 benchmark: online LTR with top-k feedback vs. ranking bandits.

Three modes, each writing one JSON file (default ``data_processed/experiments/level1/<mode>.json``)
and printing a short text summary:

``tune``           Equal-budget tuning: every arm with hyperparameters runs a grid of exactly
                   G configs (``--grid-size``, default 5; entry 0 is the arm's theory /
                   paper default; grids documented at ``TUNING_CANDIDATES``) on separate
                   seeds (``--seed-offset`` 1000, 3 seeds). Per (env, k, arm) the config with
                   the lowest mean final average regret (``--tune-measure``, default DCG) or,
                   on contextual envs, the highest mean average NDCG@10 wins. Writes
                   ``tuned.json``; ``level1 --tuned`` then runs those configs and records
                   ``config`` / ``config_source`` per result. Arms without
                   hyperparameters (``random``) are run untuned and listed as such.
``level1``         arms x environments x k x seeds. Non-contextual arms
                   (``ranking_bandits.NONCONTEXTUAL_ARMS``) run on E1 / E2 / E3-switch /
                   E3-drift; contextual arms (``CONTEXTUAL_ARMS``) run on the synthetic E4
                   and on LETOR 4.0 (``--envs e4_letor``; files under data_processed/letor/
                   <dataset>/Fold<i>/, one env per ``--letor-dataset``). Each learner is wrapped in
                   ``TopKFeedbackGuard``, so it only ever sees R[sigma[:k]]. The two
                   full-information baselines are flagged and counted separately. At a given
                   seed every arm faces the same relevance and context sequence (common
                   random numbers).
``e1``             Replication of Chaudhuri & Tewari (JMLR 2017) Figs. 1-3 with Algorithm 1:
                   sweep the number of blocks K at k = 1 (Fig. 1), sweep k at K = 200
                   (Fig. 2), and compare with full-information FTPL (Fig. 3), then
                   evaluate the Phase-0 exit gate.
``grad-variance``  Variance and bias of each Algorithm-2 gradient estimator, exact
                   vs. practical denominator. Computed by exact enumeration of P_t over the
                   observed top-1 / top-2 prefix, at weights taken from an Algorithm-2 run
                   on the synthetic linear environment.

Paper setup behind Figs. 1-3 (read from the JMLR PDF, Sec. 4.1 and the figure images):
    * DCG, binary relevance, m = 20 items, T = 10,000 rounds.
    * A fixed "true" relevance vector with 5 relevant and 15 irrelevant items. Each
      round's R_t is a copy with every entry flipped independently "with a small
      probability". The value is NOT given; we assume ``--flip-prob 0.05``.
    * Algorithm 1 + FTPL (uniform perturbations on [0, 1/eps]^m). The paper states
      eps = O(1/sqrt(mK)) (Cor. 10), with constants unstated; we use exactly 1/sqrt(mK)
      and expose ``--epsilon-scale`` (eps = scale / sqrt(mK)).
    * Plotted quantity: average regret, i.e. cumulative DCG regret up to t divided by t.
      We use the best fixed ranking in hindsight up to t as comparator (the paper does not
      say whether its comparator uses the prefix or the full horizon).
    * Fig. 1: k = 1, K in {10, 200, 400}. Final average regret read off the plot is about
      0.285 / 0.277 / 0.43. K = 200 falls fastest; the text calls K ~ 200
      (block size 50) optimal.
    * Fig. 2: K = 200, k in {1, 5, 10}. Final average regret is about 0.277 / 0.087 / 0.057.
    * Fig. 3: K = 200, top-1 feedback vs. full-information FTPL, plotted from t = 1000
      (both curves start at about 0.365). Final: top-1 about 0.277, full-info about 0.037.
    * The paper shows single curves and reports no seeds or error bars.

Examples::

    python experiments/level1_benchmark.py e1 --seeds 20
    python experiments/level1_benchmark.py level1 --seeds 10
    python experiments/level1_benchmark.py level1 --envs e4_letor --letor-dataset MQ2007 MQ2008
    python experiments/level1_benchmark.py tune --seeds 3 --grid-size 5      # -> level1/tuned.json
    python experiments/level1_benchmark.py level1 --tuned                    # run the tuned configs
    python experiments/level1_benchmark.py grad-variance --seeds 10
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from functools import partial  # noqa: E402
from typing import Dict, List, Optional, Tuple, Union  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ecommerce_ner.ltr_envs import (  # noqa: E402
    MEASURES,
    HindsightRegret,
    OracleRegret,
    SyntheticLinearEnv,
    TopKFeedbackGuard,
    is_contextual,
    make_env,
)
from ecommerce_ner.online_ltr import (  # noqa: E402
    CONTEXTUAL_SURROGATES,
    MIN_FEEDBACK,
    ContextualTopKRanker,
    dcg_gain,
)
from ecommerce_ner.ranking_bandits import (  # noqa: E402
    CONTEXTUAL_ARMS,
    FULL_INFO_ARMS,
    NONCONTEXTUAL_ARMS,
    make_contextual_arm,
    make_noncontextual_arm,
)

logger = logging.getLogger("level1_benchmark")

DEFAULT_OUT_DIR = REPO / "data_processed" / "experiments" / "level1"
DEFAULT_LETOR_DIR = REPO / "data_processed" / "letor"
NONCONTEXTUAL_ENV_NAMES = ("e1", "e2", "e3_switch", "e3_drift")

# Environments built once in the parent (e.g. LETOR data) and inherited by forked workers.
_ENV_CACHE: Dict[str, object] = {}


# ---------------------------------------------------------------------------
# Single runs (executed in worker processes)
# ---------------------------------------------------------------------------

def _seed(*parts) -> int:
    """Deterministic 32-bit seed from ints / strings."""
    ints = [p if isinstance(p, int) else zlib.crc32(str(p).encode()) for p in parts]
    return int(np.random.SeedSequence(ints).generate_state(1)[0])


def checkpoint_grid(horizon: int, n: int) -> np.ndarray:
    return np.unique(np.linspace(horizon / n, horizon, n).round().astype(int))


def _get_env(spec: dict):
    key = spec.get("cache_key")
    if key is not None and key in _ENV_CACHE:
        return _ENV_CACHE[key]
    return make_env(spec["name"], **spec.get("kwargs", {}))


def run_job(job: dict) -> dict:
    """Play one (environment, arm, k, seed) run; return regret at checkpoints and summaries."""
    env = _get_env(job["env"])
    T, k, seed = job["horizon"], job["k"], job["seed"]
    cps = checkpoint_grid(T, job["n_checkpoints"])
    env_rng = np.random.default_rng(_seed(seed, "env", job["env"]["name"]))
    arm_seed = _seed(seed, "arm", job["arm"])
    contextual = is_contextual(env)
    curves = {meas: np.zeros(len(cps)) for meas in MEASURES}
    arm_kwargs = resolve_arm_kwargs(job["arm"], job.get("arm_kwargs", {}))

    if contextual:
        env.reset(env_rng)
        arm = make_contextual_arm(job["arm"], env.d, k, T, env.max_grade, arm_seed, **arm_kwargs)
        tracker = OracleRegret(job["precision_n"])
    else:
        R_all = env.sample(T, env_rng)
        if job["arm"] == "zt_nw2":
            arm_kwargs.setdefault("n", min(job["precision_n"], env.m))   # play the P@n game we score
        arm = make_noncontextual_arm(job["arm"], env.m, k, T, env.max_grade, arm_seed, **arm_kwargs)
        tracker = HindsightRegret(env.m, job["precision_n"])
    guard = TopKFeedbackGuard(arm, k, contextual=contextual)

    ci = 0
    t0 = time.perf_counter()
    for t in range(T):
        if contextual:
            X, R = env.sample_round(env_rng)
            sigma = guard.play(R, X)
        else:
            R = R_all[t]
            sigma = guard.play(R)
        tracker.update(sigma, R)
        if ci < len(cps) and t + 1 == cps[ci]:
            reg = tracker.regret()
            for meas in MEASURES:
                curves[meas][ci] = reg[meas]
            ci += 1
    wall = time.perf_counter() - t0
    return {"key": job["key"], "seed": seed, "checkpoints": cps.tolist(),
            "cum_regret": {m_: c.tolist() for m_, c in curves.items()},
            "avg_ndcg10": tracker.ndcg_sum / T, "wall_time_s": wall,
            "feedback": guard.summary()}


def _pool_map(fn, jobs: List[dict], workers: int) -> List[dict]:
    if workers <= 1 or len(jobs) == 1:
        return [fn(j) for j in jobs]
    out = []
    ctx = mp.get_context("fork")
    with ctx.Pool(min(workers, len(jobs))) as pool:
        for i, res in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
            out.append(res)
            if i % max(1, len(jobs) // 10) == 0 or i == len(jobs):
                logger.info("  %d / %d runs done", i, len(jobs))
    return out


def _stats(values) -> Dict[str, object]:
    a = np.asarray(values, dtype=float)
    std = a.std(axis=0, ddof=1) if a.shape[0] > 1 else np.zeros_like(a[0] if a.ndim > 1 else a.mean())
    return {"mean": np.round(a.mean(axis=0), 6).tolist(), "std": np.round(std, 6).tolist()}


def aggregate(results: List[dict]) -> Dict[tuple, dict]:
    """Group run results by key and compute mean/std curves across seeds."""
    groups: Dict[tuple, List[dict]] = {}
    for r in results:
        groups.setdefault(tuple(r["key"]), []).append(r)
    out = {}
    for key, runs in groups.items():
        runs.sort(key=lambda r: r["seed"])
        cps = np.asarray(runs[0]["checkpoints"], dtype=float)
        entry = {"n_seeds": len(runs), "seeds": [r["seed"] for r in runs], "checkpoints": runs[0]["checkpoints"],
                 "cum_regret": {}, "avg_regret": {}, "final_regret": {}, "final_avg_regret": {},
                 "auc_avg_regret": {}}
        for meas in MEASURES:
            cum = np.array([r["cum_regret"][meas] for r in runs])
            avg = cum / cps
            entry["cum_regret"][meas] = _stats(cum)
            entry["avg_regret"][meas] = _stats(avg)
            entry["final_regret"][meas] = {**_stats(cum[:, -1]), "per_seed": np.round(cum[:, -1], 6).tolist()}
            entry["final_avg_regret"][meas] = {**_stats(avg[:, -1]), "per_seed": np.round(avg[:, -1], 6).tolist()}
            auc = avg.mean(axis=1)   # mean of the average-regret curve over checkpoints
            entry["auc_avg_regret"][meas] = {**_stats(auc), "per_seed": np.round(auc, 6).tolist()}
        entry["avg_ndcg10"] = _stats([r["avg_ndcg10"] for r in runs])
        entry["wall_time_s"] = _stats([r["wall_time_s"] for r in runs])
        fb = [r["feedback"] for r in runs]
        entry["feedback"] = {"k": fb[0]["k"], "full_info": fb[0]["full_info"],
                             "max_revealed_per_round": max(f["max_revealed_per_round"] for f in fb),
                             "revealed_total_mean": float(np.mean([f["revealed_total"] for f in fb])),
                             "feedback_used_per_round": fb[0].get("feedback_used_per_round", fb[0]["k"]),
                             "used_total_mean": float(np.mean([f.get("used_total", f["revealed_total"])
                                                               for f in fb])),
                             "full_info_rounds_mean": float(np.mean([f["full_info_rounds"] for f in fb]))}
        out[key] = entry
    return out


def _write(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)
    print(f"\nWrote {path}")


def _paired(entry_a: dict, entry_b: dict, field: str = "final_avg_regret", meas: str = "dcg") -> dict:
    """Paired (same seeds, same relevance sequences) difference a - b with its standard error."""
    a = np.asarray(entry_a[field][meas]["per_seed"])
    b = np.asarray(entry_b[field][meas]["per_seed"])
    d = a - b
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return {"mean_diff": round(float(d.mean()), 6), "se": round(float(se), 6),
            "z": round(float(d.mean() / se), 2) if se > 0 else None}


# ---------------------------------------------------------------------------
# Hyperparameter grids (mode ``tune``) and JSON arm configs
# ---------------------------------------------------------------------------
#
# An arm config is a JSON dict of constructor kwargs, so it can be written to
# tuned.json and recorded with every result. ``resolve_arm_kwargs`` turns the
# two non-JSON knobs into schedules: ``eta0`` / ``gamma0`` mean eta_t = eta0 / t^{2/3}
# and gamma_t = gamma0 / t^{1/3} for Algorithm 2 (the paper's experimental
# schedules, Sec. 4.2), and eta_t = eta0 / sqrt(t) for full-information ListNet.
#
# Each tunable arm has an ordered candidate list; the grid of size G is its first
# G entries (G <= 9), so every arm gets exactly G configs. Entry 0 is always the
# arm's default: the theory value where its paper gives one, otherwise the value
# its paper's experiments used (or our documented default). The rest step away
# from it, a decade either side first, then finer. Per arm (default first):
#
# alg1           FTPL eps = epsilon_scale / sqrt(mK), K = blocks_scale * Cor. 9's rate
#                (both 1 = theory); varies one knob at a time over {0.1, 10, 0.3, 3, ...}.
# ftpl_full      eps = epsilon_scale / sqrt(mT); epsilon_scale 1 (theory), 0.1, 10, 0.3, 3, ...
# egreedy        constant epsilon 0.1 (our default; no theory value), 0.01, 0.3, 0.03, 0.05, ...
# cascade_ucb1   alpha 1.5 (Kveton et al.), 0.15, 5, 0.5, 0.05, ...
# cascade_klucb  level = level_scale log t + c log log t; (1, 3) (paper), c = 0 with
#                level_scale 1, 0.3, 0.1, then level_scale 2, ...
# pbm_ucb        delta = delta_scale (1 + eps) log t; delta_scale 1 (paper), 0.1, 3, 0.3, 0.03, ...
# toprank        delta = min(0.5, delta_scale / T); delta_scale 1 (Thm. 1), 100, 1e4, 10, 1000, ...
# ranked_exp3    Exp3 gamma = gamma_scale * Auer et al.'s value (capped at 1); 1, 0.1, 10, 0.3, 3, ...
# zt_nw2         Theorem 14's eta, gamma (gamma = eta K V clips to 1, i.e. uniform play, for
#                any T < K^2 log K); then beta = 0 (Lattimore & Szepesvari Remark 2: still
#                gives the expected-regret bound Theorem 14 states), then gamma in {0.1, 0.01}
#                at eta_scale 1 and 10, ... (a fixed gamma < eta K V is outside the analysis)
# alg2_*         (eta0, gamma0) = (0.01, 0.1) (paper Sec. 4.2), eta0 0.1 / 0.001 / 1,
#                gamma0 0.3, ...
# listnet_full   eta0 0.01 (our default), 0.1, 0.001, 1, 0.03, ...
# cascade_linucb c 1.0 (our default; Theorem 1's value is ~10 and is in the grid), 0.1, 10, 0.3, 3, ...
# cascade_lints  noise_sd 1 (paper), 0.1, 10, 0.3, 3, ...
# lin_egreedy    epsilon as egreedy.
# dbgd           (delta, step) = (1, 0.01) (Yue & Joachims / PDGD paper), step 0.1, 0.001,
#                (0.3, 0.03), (3, 0.03), ...
# pdgd           lr 0.1 (paper), 0.01, 1, 0.03, 0.3, ...
#
# ``random`` has no hyperparameters and is never tuned.

_DECADES = (1.0, 0.1, 10.0, 0.3, 3.0, 0.03, 30.0, 0.5, 2.0)


def _scaled(name: str, default: float, factors=_DECADES) -> List[dict]:
    return [{} if f == 1.0 else {name: round(default * f, 10)} for f in factors]


_EPS_GRID = [{}] + [{"epsilon": e} for e in (0.01, 0.3, 0.03, 0.05, 0.2, 0.003, 0.5, 0.15)]
_ALG2_GRID = [{}, {"eta0": 0.1}, {"eta0": 0.001}, {"eta0": 1.0}, {"gamma0": 0.3},
              {"eta0": 0.1, "gamma0": 0.03}, {"eta0": 0.03}, {"eta0": 0.003}, {"gamma0": 0.03}]

TUNING_CANDIDATES: Dict[str, List[dict]] = {
    # non-contextual
    "alg1": [{}, {"epsilon_scale": 0.1}, {"epsilon_scale": 10.0}, {"blocks_scale": 0.3},
             {"blocks_scale": 3.0}, {"epsilon_scale": 0.3}, {"epsilon_scale": 3.0},
             {"blocks_scale": 0.5}, {"blocks_scale": 2.0}],
    "ftpl_full": _scaled("epsilon_scale", 1.0),
    "egreedy": _EPS_GRID,
    "cascade_ucb1": [{}] + [{"alpha": a} for a in (0.15, 5.0, 0.5, 0.05, 1.0, 3.0, 0.25, 0.1)],
    "cascade_klucb": [{}, {"c": 0.0}, {"c": 0.0, "level_scale": 0.3}, {"c": 0.0, "level_scale": 0.1},
                      {"level_scale": 2.0}, {"c": 1.0}, {"c": 0.0, "level_scale": 0.5},
                      {"c": 0.0, "level_scale": 0.03}, {"level_scale": 0.5}],
    "pbm_ucb": [{}] + [{"delta_scale": d} for d in (0.1, 3.0, 0.3, 0.03, 10.0, 0.5, 2.0, 0.01)],
    "toprank": [{}] + [{"delta_scale": d} for d in (100.0, 1e4, 10.0, 1000.0, 3.0, 30.0, 300.0, 3000.0)],
    "ranked_exp3": _scaled("gamma_scale", 1.0),
    "zt_nw2": [{}, {"bias_correction": False}, {"gamma": 0.1}, {"gamma": 0.01},
               {"gamma": 0.1, "eta_scale": 10.0}, {"gamma": 0.01, "eta_scale": 10.0},
               {"gamma": 0.03, "eta_scale": 3.0}, {"gamma": 0.3}, {"gamma": 0.01, "eta_scale": 100.0}],
    # contextual
    **{f"alg2_{s}": _ALG2_GRID for s in CONTEXTUAL_SURROGATES},
    "listnet_full": [{}] + [{"eta0": e} for e in (0.1, 0.001, 1.0, 0.03, 0.003, 0.3, 0.0003, 3.0)],
    "cascade_linucb": _scaled("c", 1.0),
    "cascade_lints": _scaled("noise_sd", 1.0),
    "lin_egreedy": _EPS_GRID,
    "dbgd": [{}, {"step": 0.1}, {"step": 0.001}, {"delta": 0.3, "step": 0.03}, {"delta": 3.0, "step": 0.03},
             {"step": 0.03}, {"step": 0.003}, {"delta": 0.3}, {"delta": 3.0}],
    "pdgd": [{}] + [{"lr": v} for v in (0.01, 1.0, 0.03, 0.3, 0.003, 3.0, 0.05, 0.2)],
}
NO_HYPERPARAMETERS = ("random",)
DEFAULT_GRID_SIZE = 5


def tuning_grid(arm: str, size: int = DEFAULT_GRID_SIZE) -> List[dict]:
    """The first ``size`` candidate configs of ``arm`` (entry 0 = its default)."""
    if arm in NO_HYPERPARAMETERS:
        return [{}]
    cands = TUNING_CANDIDATES[arm]
    if not 1 <= size <= len(cands):
        raise ValueError(f"grid size must be in [1, {len(cands)}] for {arm}, got {size}")
    return [dict(c) for c in cands[:size]]


def _power_schedule(c: float, p: float, t: int) -> float:
    return c / t ** p


def resolve_arm_kwargs(arm: str, config: dict) -> dict:
    """JSON config -> constructor kwargs (``eta0`` / ``gamma0`` become picklable c / t^p schedules)."""
    kw = dict(config)
    if arm.startswith("alg2_"):
        if "eta0" in kw:
            kw["eta"] = partial(_power_schedule, kw.pop("eta0"), 2 / 3)
        if "gamma0" in kw:
            kw["gamma"] = partial(_power_schedule, kw.pop("gamma0"), 1 / 3)
    elif arm == "listnet_full" and "eta0" in kw:
        kw["eta"] = partial(_power_schedule, kw.pop("eta0"), 0.5)
    return kw


# ---------------------------------------------------------------------------
# Environments / job plans shared by level1 and tune
# ---------------------------------------------------------------------------

def build_env_specs(args, envs: List[str]) -> Dict[str, dict]:
    """Env name -> spec. ``e4_letor`` expands to one ``e4_letor[<dataset>]`` per --letor-dataset."""
    env_specs: Dict[str, dict] = {}
    for name in envs:
        if name in NONCONTEXTUAL_ENV_NAMES:
            kw = {"m": args.m}
            if name in ("e1", "e3_switch"):
                kw["flip_prob"] = args.flip_prob
            env_specs[name] = {"name": name, "kwargs": kw}
        elif name == "e4_synthetic":
            env_specs[name] = {"name": name, "kwargs": {"d": args.d, "m": args.ctx_m,
                                                        "max_grade": args.synthetic_max_grade}}
        elif name == "e4_letor":
            root = str(args.letor_dir or DEFAULT_LETOR_DIR)
            for dataset in args.letor_dataset:
                kw = {"letor_dir": root, "dataset": dataset, "fold": args.letor_fold,
                      "split": args.letor_split, "normalize": args.letor_normalize,
                      "max_docs": args.letor_max_docs}
                key = f"letor:{json.dumps(kw, sort_keys=True)}"
                if key not in _ENV_CACHE:
                    _ENV_CACHE[key] = make_env("e4_letor", **dict(kw))   # load once, share via fork
                env_specs[f"e4_letor[{dataset}]"] = {"name": "e4_letor", "kwargs": kw, "cache_key": key}
        else:
            raise SystemExit(f"Unknown env {name}")
    return env_specs


def arm_plan(args, env_specs: Dict[str, dict]):
    """(env name, spec, k, arm, horizon) for every runnable combination, plus the skipped ones."""
    plan, skipped = [], []
    for name, spec in env_specs.items():
        contextual = name.startswith("e4")
        arms = args.ctx_arms if contextual else args.arms
        T = args.ctx_horizon if contextual else args.horizon
        for k, arm in itertools.product(args.k, arms):
            if contextual and arm.startswith("alg2_") and k < MIN_FEEDBACK[arm[5:]]:
                skipped.append({"env": name, "k": k, "arm": arm,
                                "reason": f"needs top-{MIN_FEEDBACK[arm[5:]]} feedback"})
                continue
            if not contextual and k > args.m:
                continue
            plan.append((name, spec, k, arm, T))
    return plan, skipped


def _job(args, key: list, spec: dict, k: int, arm: str, T: int, seed: int, config: dict) -> dict:
    extra = {"click_model": args.click_model} if arm in ("dbgd", "pdgd") else {}
    return {"key": key, "env": spec, "arm": arm, "k": k, "seed": seed, "horizon": T,
            "n_checkpoints": args.checkpoints, "precision_n": args.precision_n,
            "arm_kwargs": {**extra, **config}}


def _seeds(args) -> range:
    return range(args.seed_offset, args.seed_offset + args.seeds)


# ---------------------------------------------------------------------------
# Mode: level1
# ---------------------------------------------------------------------------

def load_tuned(path: Union[str, Path]) -> dict:
    payload = json.loads(Path(path).read_text())
    if payload.get("mode") != "tune":
        raise SystemExit(f"{path} is not a tune output")
    return payload


def config_for(tuned: Optional[dict], env: str, k: int, arm: str) -> Tuple[dict, str]:
    """Config an arm runs with in ``level1``, and where it came from."""
    if arm in NO_HYPERPARAMETERS:
        return {}, "untuned (no hyperparameters)"
    if tuned is None:
        return {}, "default"
    entry = tuned["selection"].get(env, {}).get(str(k), {}).get(arm)
    if entry is None:
        return {}, "default (no tuned entry)"
    return dict(entry["config"]), f"tuned (grid index {entry['index']} of {tuned['grid_size']})"


def mode_level1(args) -> dict:
    envs = list(args.envs)
    if args.letor_dir and "e4_letor" not in envs:
        envs.append("e4_letor")
    env_specs = build_env_specs(args, envs)
    tuned = load_tuned(args.tuned) if args.tuned else None
    plan, skipped = arm_plan(args, env_specs)
    jobs, used = [], {}
    for name, spec, k, arm, T in plan:
        cfg, source = config_for(tuned, name, k, arm)
        used[(name, k, arm)] = {"config": cfg, "config_source": source}
        jobs.extend(_job(args, [name, k, arm], spec, k, arm, T, seed, cfg) for seed in _seeds(args))
    logger.info("level1: %d runs (%d envs, k=%s, %d seeds%s) on %d workers", len(jobs), len(env_specs),
                args.k, args.seeds, ", tuned configs" if tuned else "", args.workers)
    t0 = time.time()
    agg = aggregate(_pool_map(run_job, jobs, args.workers))
    results = []
    for (env, k, arm), entry in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1],
                                                                  kv[1]["final_regret"]["dcg"]["mean"])):
        used_k = entry["feedback"]["feedback_used_per_round"]
        note = (f"learns from the top-{used_k} of the k={k} revealed values"
                if arm not in FULL_INFO_ARMS and used_k < k else None)
        results.append({"env": env, "k": k, "arm": arm, "contextual": env.startswith("e4"),
                        "full_info": arm in FULL_INFO_ARMS, "feedback_note": note, **used[(env, k, arm)],
                        "regret_comparator": "per-round ideal ranking" if env.startswith("e4")
                        else "best fixed ranking in hindsight", **entry})
    payload = {"mode": "level1", "created": datetime.now(timezone.utc).isoformat(),
               "total_wall_s": round(time.time() - t0, 2), "config": _config(args, envs=list(env_specs)),
               "tuned_file": str(args.tuned) if args.tuned else None,
               "results": results, "skipped": skipped}
    _print_level1(payload)
    return payload


def _print_level1(payload: dict) -> None:
    rows = payload["results"]
    for (env, k), grp in itertools.groupby(rows, key=lambda r: (r["env"], r["k"])):
        grp = list(grp)
        print(f"\n== {env}  k={k}  T={grp[0]['checkpoints'][-1]}  seeds={grp[0]['n_seeds']}  "
              f"(regret vs {grp[0]['regret_comparator']})")
        print(f"{'arm':<24}{'DCG regret':>20}{'SumLoss regret':>22}{'P@n regret':>18}{'NDCG@10':>16}{'s/run':>8}"
              "  config")
        for r in grp:
            f = r["final_regret"]
            tag = " (full)" if r["full_info"] else ""
            if r.get("feedback_note"):
                tag = f" (top-{r['feedback']['feedback_used_per_round']})"
            print(f"{(r['arm'] + tag):<24}"
                  f"{f['dcg']['mean']:>12.1f} ±{f['dcg']['std']:<6.1f}"
                  f"{f['sumloss']['mean']:>14.1f} ±{f['sumloss']['std']:<6.1f}"
                  f"{f['precision']['mean']:>10.1f} ±{f['precision']['std']:<6.1f}"
                  f"{r['avg_ndcg10']['mean']:>9.3f} ±{r['avg_ndcg10']['std']:<5.3f}"
                  f"{r['wall_time_s']['mean']:>8.2f}  {json.dumps(r['config'])} [{r['config_source']}]")
    for s in payload["skipped"]:
        print(f"skipped {s['env']} k={s['k']} {s['arm']}: {s['reason']}")
    if any(r.get("feedback_note") for r in rows):
        print("(top-j): the arm's update reads only the top-j of the k revealed values "
              "(Algorithm 2's estimators), so its row at k > j repeats its k = j run.")


# ---------------------------------------------------------------------------
# Mode: tune (equal-budget grid search on separate seeds)
# ---------------------------------------------------------------------------

def mode_tune(args) -> dict:
    """Run every tunable arm's G-config grid; pick per (env, k) by the mean over tuning seeds.

    Non-contextual envs: lowest mean final average regret (cumulative / T) of
    ``--tune-measure``. Contextual envs: highest mean average NDCG@10. Ties go to the
    lower grid index, i.e. to the default.
    """
    envs = list(args.envs)
    env_specs = build_env_specs(args, envs)
    plan, skipped = arm_plan(args, env_specs)
    G = args.grid_size
    jobs, untuned, tuned_plan = [], set(), []
    for name, spec, k, arm, T in plan:
        if arm in NO_HYPERPARAMETERS:
            untuned.add(arm)
            continue
        tuned_plan.append((name, k, arm))
        for i, cfg in enumerate(tuning_grid(arm, G)):
            jobs.extend(_job(args, [name, k, arm, i], spec, k, arm, T, seed, cfg) for seed in _seeds(args))
    logger.info("tune: %d runs (%d (env, k, arm) cells x %d configs x %d seeds) on %d workers",
                len(jobs), len(tuned_plan), G, args.seeds, args.workers)
    t0 = time.time()
    agg = aggregate(_pool_map(run_job, jobs, args.workers))

    selection: Dict[str, Dict[str, Dict[str, dict]]] = {}
    for name, k, arm in tuned_plan:
        contextual = name.startswith("e4")
        rows = []
        for i, cfg in enumerate(tuning_grid(arm, G)):
            e = agg[(name, k, arm, i)]
            far = e["final_avg_regret"]
            score = e["avg_ndcg10"] if contextual else far[args.tune_measure]
            rows.append({"index": i, "config": cfg, "score": score["mean"], "score_std": score["std"],
                         "final_avg_regret": {m_: far[m_]["mean"] for m_ in MEASURES},
                         "avg_ndcg10": e["avg_ndcg10"]["mean"], "wall_time_s": e["wall_time_s"]["mean"]})
        scores = np.array([r["score"] for r in rows])
        best = int(np.argmax(scores) if contextual else np.argmin(scores))   # first index on ties
        selection.setdefault(name, {}).setdefault(str(k), {})[arm] = {
            "config": rows[best]["config"], "index": best, "is_default": best == 0,
            "score": rows[best]["score"], "grid": rows}
    grids = {arm: tuning_grid(arm, G) for arm in sorted({a for _, _, a in tuned_plan})}
    payload = {"mode": "tune", "created": datetime.now(timezone.utc).isoformat(),
               "total_wall_s": round(time.time() - t0, 2), "config": _config(args, envs=list(env_specs)),
               "grid_size": G, "seeds": list(_seeds(args)),
               "criterion": {"noncontextual": f"min mean final average {args.tune_measure} regret",
                             "contextual": "max mean average NDCG@10", "ties": "lowest grid index"},
               "grids": grids, "untuned_arms": sorted(untuned), "selection": selection, "skipped": skipped}
    _print_tune(payload)
    return payload


def _print_tune(payload: dict) -> None:
    print(f"\nTuning: G={payload['grid_size']} configs per arm, seeds {payload['seeds']}; "
          f"{payload['criterion']['noncontextual']} / {payload['criterion']['contextual']}")
    for env, by_k in payload["selection"].items():
        for k, by_arm in by_k.items():
            print(f"\n== {env}  k={k}")
            for arm, sel in by_arm.items():
                scores = " ".join(f"{r['score']:.4g}" for r in sel["grid"])
                print(f"{arm:<16} best #{sel['index']} {json.dumps(sel['config']):<40} grid scores: {scores}")
    if payload["untuned_arms"]:
        print(f"\nuntuned (no hyperparameters): {', '.join(payload['untuned_arms'])}")


# ---------------------------------------------------------------------------
# Mode: e1 (paper Figs. 1-3)
# ---------------------------------------------------------------------------

def mode_e1(args) -> dict:
    spec = {"name": "e1", "kwargs": {"m": args.m, "n_relevant": args.n_relevant, "flip_prob": args.flip_prob}}
    seeds = range(args.seed_offset, args.seed_offset + args.seeds)
    m, T = args.m, args.horizon

    def alg1_kwargs(K: int) -> dict:
        kw = {"n_blocks": K}
        if args.epsilon_scale != 1.0:
            kw["epsilon"] = args.epsilon_scale / np.sqrt(m * K)
        return kw

    base = {"env": spec, "horizon": T, "n_checkpoints": args.checkpoints, "precision_n": args.precision_n}
    jobs = []
    for K in args.blocks:
        for s in seeds:
            jobs.append({**base, "key": ["fig1", 1, K], "arm": "alg1", "k": 1, "seed": s, "arm_kwargs": alg1_kwargs(K)})
    for k in args.ks:
        for s in seeds:
            jobs.append({**base, "key": ["fig2", k, args.k_blocks], "arm": "alg1", "k": k, "seed": s,
                         "arm_kwargs": alg1_kwargs(args.k_blocks)})
    ftpl_kw = {} if args.epsilon_scale == 1.0 else {"epsilon": args.epsilon_scale / np.sqrt(m * T)}
    for s in seeds:
        jobs.append({**base, "key": ["fig3", m, 0], "arm": "ftpl_full", "k": m, "seed": s, "arm_kwargs": ftpl_kw})
    logger.info("e1: %d runs on %d workers", len(jobs), args.workers)
    t0 = time.time()
    agg = aggregate(_pool_map(run_job, jobs, args.workers))

    fig1 = {K: agg[("fig1", 1, K)] for K in args.blocks}
    fig2 = {k: agg[("fig2", k, args.k_blocks)] for k in args.ks}
    full = agg[("fig3", m, 0)]
    gate = _e1_gate(fig1, fig2, full, args)
    payload = {"mode": "e1", "created": datetime.now(timezone.utc).isoformat(),
               "total_wall_s": round(time.time() - t0, 2), "config": _config(args),
               "paper_reference": {
                   "fig1_final_avg_regret_k1": {"10": 0.285, "200": 0.277, "400": 0.43},
                   "fig2_final_avg_regret_K200": {"1": 0.277, "5": 0.087, "10": 0.057},
                   "fig3_final_avg_regret": {"top1": 0.277, "full_info": 0.037},
                   "note": "read off the paper's figures (single runs, no error bars)"},
               "fig1_blocks": {str(K): e for K, e in fig1.items()},
               "fig2_feedback": {str(k): e for k, e in fig2.items()},
               "fig3_full_info": full, "gate": gate}
    _print_e1(payload)
    return payload


def _e1_gate(fig1: dict, fig2: dict, full: dict, args) -> dict:
    def val(e, field):
        return e[field]["dcg"]["mean"]

    auc = {K: val(e, "auc_avg_regret") for K, e in fig1.items()}
    fin = {K: val(e, "final_avg_regret") for K, e in fig1.items()}
    best_auc, best_fin = min(auc, key=auc.get), min(fin, key=fin.get)
    lo, hi = args.near_k
    ks = sorted(fig2)
    fin_k = [val(fig2[k], "final_avg_regret") for k in ks]
    auc_k = [val(fig2[k], "auc_avg_regret") for k in ks]
    paired_blocks = {}
    ref = args.k_blocks if args.k_blocks in fig1 else None
    if ref is not None:
        for K in fig1:
            if K != ref:
                paired_blocks[f"K={K} minus K={ref}"] = {
                    "final": _paired(fig1[K], fig1[ref]),
                    "auc": _paired(fig1[K], fig1[ref], "auc_avg_regret")}
    paired_k = {f"k={a} minus k={b}": {"final": _paired(fig2[a], fig2[b]),
                                       "auc": _paired(fig2[a], fig2[b], "auc_avg_regret")}
                for a, b in zip(ks[:-1], ks[1:])}
    top1 = fig2.get(1)
    gate = {
        "blocks": {"best_K_by_auc": best_auc, "best_K_by_final": best_fin, "near_range": [lo, hi],
                   "pass": bool(lo <= best_auc <= hi), "auc_avg_regret": auc, "final_avg_regret": fin,
                   "paired_vs_K_ref": paired_blocks},
        "feedback": {"ks": ks, "final_avg_regret": fin_k, "auc_avg_regret": auc_k,
                     "pass": bool(all(a > b for a, b in zip(fin_k[:-1], fin_k[1:])) and
                                  all(a > b for a, b in zip(auc_k[:-1], auc_k[1:]))),
                     "paired_consecutive": paired_k},
        "full_info": {"full_final_avg_regret": val(full, "final_avg_regret"),
                      "top1_final_avg_regret": val(top1, "final_avg_regret") if top1 else None,
                      "pass": bool(top1 is None or val(full, "final_avg_regret") < val(top1, "final_avg_regret"))},
    }
    gate["pass"] = gate["blocks"]["pass"] and gate["feedback"]["pass"]
    return gate


def _print_e1(p: dict) -> None:
    cfg = p["config"]
    print(f"\nE1 replication: m={cfg['m']} T={cfg['horizon']} flip={cfg['flip_prob']} "
          f"eps-scale={cfg['epsilon_scale']} seeds={cfg['seeds']}   (average DCG regret = cum/t)")
    cps = p["fig3_full_info"]["checkpoints"]
    marks = [c for c in (1000, 2000, 5000) if c in cps] or cps[len(cps) // 4: len(cps) // 4 + 1]

    def row(label, e):
        avg = e["avg_regret"]["dcg"]["mean"]
        pts = "".join(f"{avg[cps.index(c)]:>9.3f}" for c in marks)
        f = e["final_avg_regret"]["dcg"]
        a = e["auc_avg_regret"]["dcg"]
        print(f"{label:<18}{pts}{f['mean']:>9.3f} ±{f['std']:<6.3f}{a['mean']:>8.3f} ±{a['std']:<6.3f}")

    head = "".join(f"{'t=' + str(c):>9}" for c in marks)
    print(f"\nFig. 1 (k=1, sweep K)\n{'':<18}{head}{'final':>9}{'':8}{'AUC':>8}")
    for K, e in p["fig1_blocks"].items():
        row(f"K={K}", e)
    print(f"\nFig. 2 (K={cfg['k_blocks']}, sweep k)\n{'':<18}{head}{'final':>9}{'':8}{'AUC':>8}")
    for k, e in p["fig2_feedback"].items():
        row(f"k={k}", e)
    print(f"\nFig. 3 full-info FTPL\n{'':<18}{head}{'final':>9}{'':8}{'AUC':>8}")
    row("FTPL full", p["fig3_full_info"])
    g = p["gate"]
    print(f"\nGate: best K by AUC = {g['blocks']['best_K_by_auc']} (by final = {g['blocks']['best_K_by_final']}), "
          f"near {g['blocks']['near_range']}: {'PASS' if g['blocks']['pass'] else 'FAIL'}")
    print(f"      regret decreasing in k {g['feedback']['ks']}: final {np.round(g['feedback']['final_avg_regret'], 3)}"
          f" AUC {np.round(g['feedback']['auc_avg_regret'], 3)}: {'PASS' if g['feedback']['pass'] else 'FAIL'}")
    print(f"      full-info below top-1: {'PASS' if g['full_info']['pass'] else 'FAIL'}")
    print(f"      OVERALL: {'PASS' if g['pass'] else 'FAIL'}")


# ---------------------------------------------------------------------------
# Mode: grad-variance (Algorithm 2 estimators)
# ---------------------------------------------------------------------------

def true_surrogate_gradient(surrogate: str, X: np.ndarray, s: np.ndarray, R: np.ndarray,
                            smoothing: float) -> np.ndarray:
    """X^T grad_s phi(s, R) with the full relevance vector (Sec. 3.2 of the paper)."""
    m = len(s)
    if surrogate == "squared":
        g = 2 * (s - R)
    elif surrogate == "kl":
        g = np.exp(s) - np.exp(R)
    elif surrogate == "svm":
        more = R[:, None] > R[None, :]                     # R_i > R_j
        viol = (1 + s[None, :] > s[:, None]) & more        # 1 + s_j > s_i
        g = viol.sum(axis=0).astype(float) - viol.sum(axis=1)
    else:
        e = np.exp((s - s.max()) / smoothing)
        q = e / e.sum()
        G = dcg_gain(R)
        g = -(G * q - q * (G @ q)) / smoothing
    return X.T @ g


def estimator_moments(est: ContextualTopKRanker, X: np.ndarray, s: np.ndarray, R: np.ndarray,
                      gamma: float) -> tuple:
    """Exact mean and total variance (trace of covariance) of z~ under P_t, by enumerating prefixes."""
    m = len(s)
    sigma_det = np.argsort(-s, kind="stable")
    k = MIN_FEEDBACK[est.surrogate]
    prefixes = list(itertools.permutations(range(m), k))
    n_pref = len(prefixes)
    zs, ps = [], []
    for pre in prefixes:
        match = all(pre[i] == sigma_det[i] for i in range(k))
        ps.append((1 - gamma) * match + gamma / n_pref)
        rest = [i for i in sigma_det if i not in pre]
        sigma = np.array(list(pre) + rest)
        zs.append(est.gradient_estimate(X, s, sigma_det, sigma, gamma, R[sigma[:k]]))
    zs, ps = np.array(zs), np.array(ps)
    mean = ps @ zs
    var = float(ps @ np.sum((zs - mean) ** 2, axis=1))
    return mean, var


def _grad_variance_job(job: dict) -> dict:
    surrogate, seed = job["surrogate"], job["seed"]
    env = SyntheticLinearEnv(d=job["d"], m=job["m"], max_grade=job["max_grade"])
    rng = np.random.default_rng(_seed(seed, "gv-env"))
    env.reset(rng)
    learner = ContextualTopKRanker(d=env.d, surrogate=surrogate, practical_denominator=True,
                                   random_state=_seed(seed, "gv-learner", surrogate))
    estimators = {name: ContextualTopKRanker(d=env.d, surrogate=surrogate, practical_denominator=flag)
                  for name, flag in (("exact", False), ("practical", True))}
    eval_rng = np.random.default_rng(_seed(seed, "gv-eval", surrogate))
    snaps = sorted(job["t_values"])
    out = []
    t = 0
    for t_snap in snaps:
        while t < t_snap - 1:             # advance the learner to round t_snap
            X, R = env.sample_round(rng)
            sigma = learner.rank(X)
            learner.observe(R[sigma[: learner.k]])
            t += 1
        gamma = 0.1 / t_snap ** (1 / 3)
        acc = {name: {"var": [], "bias": [], "mse": []} for name in estimators}
        gnorm = []
        for _ in range(job["n_contexts"]):
            X, R = env.sample_round(eval_rng)
            s = X @ learner.w
            true = true_surrogate_gradient(surrogate, X, s, R, learner.smoothing)
            gnorm.append(float(np.linalg.norm(true)))
            for name, est in estimators.items():
                mean, var = estimator_moments(est, X, s, R, gamma)
                bias = float(np.linalg.norm(mean - true))
                acc[name]["var"].append(var)
                acc[name]["bias"].append(bias)
                acc[name]["mse"].append(var + bias ** 2)
        out.append({"t": t_snap, "gamma": gamma, "true_grad_norm": float(np.mean(gnorm)),
                    **{name: {kk: float(np.mean(v)) for kk, v in a.items()} for name, a in acc.items()}})
    return {"surrogate": surrogate, "seed": seed, "snapshots": out}


def mode_grad_variance(args) -> dict:
    seeds = range(args.seed_offset, args.seed_offset + args.seeds)
    jobs = [{"surrogate": s, "seed": seed, "d": args.d, "m": args.ctx_m, "max_grade": args.synthetic_max_grade,
             "t_values": args.t_values, "n_contexts": args.n_contexts}
            for s in CONTEXTUAL_SURROGATES for seed in seeds]
    logger.info("grad-variance: %d runs on %d workers", len(jobs), args.workers)
    t0 = time.time()
    res = _pool_map(_grad_variance_job, jobs, args.workers)
    table = {}
    for surrogate in CONTEXTUAL_SURROGATES:
        runs = [r for r in res if r["surrogate"] == surrogate]
        rows = []
        for i, t_snap in enumerate(sorted(args.t_values)):
            snaps = [r["snapshots"][i] for r in runs]
            row = {"t": t_snap, "gamma": snaps[0]["gamma"],
                   "true_grad_norm": _stats([s_["true_grad_norm"] for s_ in snaps])}
            for name in ("exact", "practical"):
                row[name] = {kk: _stats([s_[name][kk] for s_ in snaps]) for kk in ("var", "bias", "mse")}
            rows.append(row)
        table[surrogate] = rows
    payload = {"mode": "grad-variance", "created": datetime.now(timezone.utc).isoformat(),
               "total_wall_s": round(time.time() - t0, 2), "config": _config(args),
               "method": "exact enumeration of P_t over the observed prefix (top-1; top-2 for svm) at "
                         "weights from a practical-denominator Algorithm-2 run on the synthetic linear env; "
                         "var = trace of covariance of z~, bias = ||E z~ - true gradient||; averaged over "
                         "n_contexts fresh (X, R) per snapshot, then mean/std over seeds",
               "results": table}
    print(f"\nAlgorithm-2 gradient estimators (m={args.ctx_m}, d={args.d}, seeds={args.seeds}); "
          "var = E||z - Ez||^2, bias = ||Ez - grad||")
    print(f"{'surrogate':<11}{'t':>7}{'gamma':>8}{'|grad|':>10}{'var exact':>12}{'var pract':>12}"
          f"{'bias exact':>12}{'bias pract':>12}{'mse exact':>12}{'mse pract':>12}")
    for surrogate, rows in table.items():
        for r in rows:
            e, p = r["exact"], r["practical"]
            print(f"{surrogate:<11}{r['t']:>7}{r['gamma']:>8.4f}{r['true_grad_norm']['mean']:>10.3g}"
                  f"{e['var']['mean']:>12.3g}{p['var']['mean']:>12.3g}{e['bias']['mean']:>12.3g}"
                  f"{p['bias']['mean']:>12.3g}{e['mse']['mean']:>12.3g}{p['mse']['mean']:>12.3g}")
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _config(args, **extra) -> dict:
    cfg = {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items() if k != "func"}
    cfg.update(extra)
    return cfg


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    def common(sp, seeds: int):
        sp.add_argument("--seeds", type=int, default=seeds, help="number of seeds (default %(default)s)")
        sp.add_argument("--seed-offset", type=int, default=0)
        sp.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
        sp.add_argument("--output", type=Path, default=None, help="JSON output path")
        sp.add_argument("--precision-n", type=int, default=5, help="n for Precision@n (default 5)")
        sp.add_argument("-v", "--verbose", action="store_true")

    def env_args(sp):
        sp.add_argument("--envs", nargs="+", default=["e1", "e2", "e3_switch", "e3_drift", "e4_synthetic"],
                        choices=list(NONCONTEXTUAL_ENV_NAMES) + ["e4_synthetic", "e4_letor"])
        sp.add_argument("--k", nargs="+", type=int, default=[1, 5], help="feedback sizes (default 1 5)")
        sp.add_argument("--arms", nargs="+", default=list(NONCONTEXTUAL_ARMS), choices=NONCONTEXTUAL_ARMS)
        sp.add_argument("--ctx-arms", nargs="+", default=list(CONTEXTUAL_ARMS), choices=CONTEXTUAL_ARMS)
        sp.add_argument("--horizon", type=int, default=10000, help="T for non-contextual envs")
        sp.add_argument("--ctx-horizon", type=int, default=10000, help="T for contextual envs")
        sp.add_argument("--m", type=int, default=20, help="items in non-contextual envs")
        sp.add_argument("--flip-prob", type=float, default=0.05, help="E1 / E3-switch flip probability")
        sp.add_argument("--d", type=int, default=10, help="synthetic feature dimension")
        sp.add_argument("--ctx-m", type=int, default=20, help="documents per synthetic query")
        sp.add_argument("--synthetic-max-grade", type=int, default=2)
        sp.add_argument("--click-model", default="perfect", choices=["perfect", "navigational", "informational"],
                        help="click simulation for DBGD / PDGD (from the revealed top-k only)")
        sp.add_argument("--letor-dir", default=None,
                        help=f"root containing <dataset>/Fold<i>/<split>.txt (default {DEFAULT_LETOR_DIR} "
                             "when e4_letor is requested)")
        sp.add_argument("--letor-dataset", nargs="+", default=["MQ2007"],
                        help="one e4_letor[<dataset>] env per dataset (default MQ2007)")
        sp.add_argument("--letor-fold", type=int, default=1)
        sp.add_argument("--letor-split", default="train")
        sp.add_argument("--letor-normalize", default="query", choices=["none", "query"],
                        help="per-query min-max feature scaling (default query: a no-op on the "
                             "LETOR 4.0 files, which ship query-normalised, and required for raw "
                             "MSLR features, on which exp-based surrogates overflow)")
        sp.add_argument("--letor-max-docs", type=int, default=None)
        sp.add_argument("--checkpoints", type=int, default=50)

    lv = sub.add_parser("level1", help="arms x environments x seeds")
    common(lv, 10)
    env_args(lv)
    lv.add_argument("--tuned", nargs="?", const=str(DEFAULT_OUT_DIR / "tuned.json"), default=None,
                    help="run the configs selected by `tune` (default file: %(const)s)")
    lv.set_defaults(func=mode_level1)

    tu = sub.add_parser("tune", help="equal-budget grid search (G configs per arm) on separate seeds")
    common(tu, 3)
    env_args(tu)
    tu.add_argument("--grid-size", type=int, default=DEFAULT_GRID_SIZE,
                    help="G, configs per tunable arm (same for all arms; default %(default)s)")
    tu.add_argument("--tune-measure", default="dcg", choices=list(MEASURES),
                    help="regret measure used to select non-contextual configs (default dcg)")
    tu.set_defaults(func=mode_tune, seed_offset=1000)

    e1 = sub.add_parser("e1", help="replicate Chaudhuri & Tewari Figs. 1-3 (Algorithm 1, E1)")
    common(e1, 20)
    e1.add_argument("--horizon", type=int, default=10000)
    e1.add_argument("--m", type=int, default=20)
    e1.add_argument("--n-relevant", type=int, default=5)
    e1.add_argument("--flip-prob", type=float, default=0.05, help="per-entry flip probability (not given in paper)")
    e1.add_argument("--blocks", nargs="+", type=int, default=[10, 25, 50, 100, 150, 200, 300, 400, 500],
                    help="K values for Fig. 1 (k=1)")
    e1.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10], help="k values for Fig. 2")
    e1.add_argument("--k-blocks", type=int, default=200, help="K used for Figs. 2-3")
    e1.add_argument("--epsilon-scale", type=float, default=1.0, help="FTPL eps = scale / sqrt(m K)")
    e1.add_argument("--near-k", nargs=2, type=int, default=[100, 400],
                    help="range counted as 'near K=200' for the gate (default 100 400)")
    e1.add_argument("--checkpoints", type=int, default=100)
    e1.set_defaults(func=mode_e1)

    gv = sub.add_parser("grad-variance", help="Algorithm-2 gradient-estimator variance, exact vs practical")
    common(gv, 10)
    gv.add_argument("--d", type=int, default=10)
    gv.add_argument("--ctx-m", type=int, default=10, help="documents per query")
    gv.add_argument("--synthetic-max-grade", type=int, default=2)
    gv.add_argument("--t-values", nargs="+", type=int, default=[1, 10, 100, 1000, 10000])
    gv.add_argument("--n-contexts", type=int, default=100)
    gv.set_defaults(func=mode_grad_variance)
    return p


def main(argv: Optional[List[str]] = None) -> dict:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    payload = args.func(args)
    default_name = "tuned.json" if args.mode == "tune" else f"{args.mode.replace('-', '_')}.json"
    out = args.output or DEFAULT_OUT_DIR / default_name
    _write(payload, Path(out))
    return payload


if __name__ == "__main__":
    main()
