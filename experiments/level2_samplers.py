#!/usr/bin/env python
"""Level 2 of the comparison study: AL samplers inside the current loop.

Every arm x seed x replay mix x budget runs through the simulated-annotator
harness (``ecommerce_ner/simulation.py``) with the same start model per seed,
budget per round, number of rounds, retraining recipe and gold test set.
Results are one JSON per run (resumable: existing files are skipped), then a
summary with 95% CIs and paired Wilcoxon tests vs the random arm.

    # main comparison, 6 seeds
    python experiments/level2_samplers.py --tag main --seeds 0 1 2 3 4 5

    # tuned arms (configs chosen by experiments/tune_level2.py on seeds 100-102,
    # read from data_processed/experiments/level2/tuned.json); tag defaults to "tuned"
    python experiments/level2_samplers.py --tuned --seeds 0 1 2 3 4 5

    # replay-mix sweep (old share 0.8 = 20/80 new/old -- the default, 0.5, 0.25 = 75/25)
    python experiments/level2_samplers.py --tag replay --arms random uncertainty-cluster \\
        --replay-ratios 0.8 0.5 0.25

    # budget sweep
    python experiments/level2_samplers.py --tag budget --arms random uncertainty --budgets 25 50 100

    # summarise only
    python experiments/level2_samplers.py --tag main --summarize-only

Arm specs: a strategy name (``margin``) or ``name=strategy:key=value,...``
(e.g. ``ltr-fast=ltr:eta0=0.1`` or ``neyman-uc=neyman:within=uncertainty-cluster``).

With ``--tuned``, an arm whose name has a chosen config in ``tuned.json`` runs
with that config (explicit spec kwargs are layered on top, which clears the
flag); its run JSON carries ``"tuned": true`` and ``"tuned_config"``, and its
file name ends in ``__tuned``. A tuned file made with a different config (the
arm was re-tuned since) is re-run. Each tuned arm also gets an
``<arm>-default`` arm (its code-default config, ``--no-defaults`` skips it) in
the same tag, so tuned vs default is compared at the same protocol. Untuned
arms run as specified (``"tuned": false``). ``ltr-fast`` is dropped from the
default arms, because the tuned ``ltr`` grid covers it.

Resuming: an existing run file is skipped only if its stored config matches
the requested protocol (strategy and kwargs, n_seed, budget, rounds, replay
ratio, retrain / start epochs, recipe, swap gate, pool subsample, beam width);
otherwise the runner stops and asks for a new ``--tag``. Every run JSON
records ``code_version`` (a hash of ``ecommerce_ner/*.py``); runs made by other
code are reported on resume and in the summary, which also flags arm groups
mixing configs. A differing earlier protocol.json is kept as
protocol_<timestamp>.json.

Replay default: ``--replay-ratios`` now defaults to 0.8. The results already
on disk under ``level2/main`` and ``level2/budget*`` were run at rr0.25 (plus
rr0.5 / rr0.8 for random and margin only); a re-run of ``--tag main`` with the
new default adds rr0.8 rows next to them, and tables compare arms only within
the same replay ratio.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# One BLAS / OpenMP thread per worker: the parallelism is across runs.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_ARMS = [
    "random", "uncertainty", "hybrid", "uncertainty-cluster", "badge", "badge-kmeanspp", "margin",
    "committee", "coreset", "neyman", "ltr", "ltr-fast=ltr:eta0=0.1",
]


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


def parse_arm(spec: str):
    """``name`` or ``name=strategy:k=v,k=v`` -> (name, strategy, kwargs)."""
    if "=" not in spec.split(":")[0]:
        name, _, rest = spec.partition(":")
        strategy = name
    else:
        name, _, rest = spec.partition("=")
        strategy, _, rest = rest.partition(":")
    kwargs = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        kwargs[k] = parse_value(v)
    return name, strategy, kwargs


DEFAULT_TUNED_PATH = ROOT / "data_processed" / "experiments" / "level2" / "tuned.json"
# Protocol keys of tuned.json that should match the evaluation run (warned about when not).
TUNED_PROTOCOL_ARGS = {"replay_ratio": "replay_ratios", "budget": "budgets", "n_rounds": "rounds",
                       "n_seed": "n_seed", "retrain_epochs": "retrain_epochs", "start_epochs": "start_epochs",
                       "recipe": "recipe", "swap_gate": "swap_gate", "pool_subsample": "pool_subsample",
                       "beam_width": "beam_width"}


def run_path(out_dir: Path, arm: str, rr: float, budget: int, seed: int, tuned: bool = False) -> Path:
    return out_dir / f"{arm}__rr{rr}__B{budget}__seed{seed}{'__tuned' if tuned else ''}.json"


def load_tuned(path) -> dict:
    """Read ``tuned.json`` written by ``experiments/tune_level2.py``."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run experiments/tune_level2.py first")
    return json.loads(path.read_text(encoding="utf-8"))


def apply_tuned(name: str, strategy: str, kwargs: dict, tuned: dict):
    """(kwargs to run with, tuning record) for one arm under ``--tuned``.

    The record is ``{"tuned": bool, "tuned_config": dict | None, ...}``; it is
    merged into the run JSON. Explicit spec kwargs override the tuned config;
    if they change a tuned key the run is not marked tuned.
    """
    chosen = tuned.get("chosen", {}).get(name)
    grid_strategy = tuned.get("grid", {}).get(name, {}).get("strategy", strategy)
    if chosen is None or grid_strategy != strategy:
        reason = tuned.get("untuned", {}).get(name) or ("tuning incomplete" if name in tuned.get("incomplete", [])
                                                        else "no tuned config")
        return dict(kwargs), {"tuned": False, "tuned_config": None, "untuned_reason": reason}
    overridden = sorted(k for k in kwargs if k in chosen and kwargs[k] != chosen[k])
    merged = {**chosen, **kwargs}
    if overridden:
        warnings.warn(f"arm {name}: spec kwargs {overridden} override the tuned config; not marked tuned")
    return merged, {"tuned": not overridden, "tuned_config": dict(chosen),
                    "tuned_index": tuned.get("chosen_index", {}).get(name),
                    "tuned_seeds": tuned.get("tuning_seeds")}


def check_tuned_protocol(tuned: dict, args) -> list:
    """Human-readable mismatches between the tuning protocol and this run's arguments."""
    out = []
    for key, attr in TUNED_PROTOCOL_ARGS.items():
        if key not in tuned.get("protocol", {}):
            continue
        want, have = tuned["protocol"][key], getattr(args, attr)
        if isinstance(have, list):
            if have != [want]:
                out.append(f"{key}: tuned at {want}, running {have}")
        elif have != want:
            out.append(f"{key}: tuned at {want}, running {have}")
    overlap = sorted(set(tuned.get("tuning_seeds", [])) & set(args.seeds))
    if overlap:
        out.append(f"evaluation seeds {overlap} were used for tuning")
    return out


#: run-config keys compared before resuming (label and seed are in the file name).
RESUME_KEYS = ("strategy", "n_seed", "budget", "n_rounds", "replay_ratio", "retrain_epochs", "start_epochs",
               "recipe", "swap_gate", "pool_subsample", "beam_width", "strategy_kwargs")
#: args that do not change results (excluded from the protocol.json comparison).
_PROTOCOL_IGNORE = {"workers", "arms", "seeds", "summarize_only", "reference", "code_version"}


class ProtocolMismatch(ValueError):
    """An existing run file was produced with a different protocol than requested."""


def code_fingerprint(root: Path = ROOT) -> str:
    """Short hash of the library code (``ecommerce_ner/**/*.py``, path + content)."""
    h = hashlib.sha256()
    for f in sorted((Path(root) / "ecommerce_ner").rglob("*.py")):
        h.update(f.relative_to(root).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def config_mismatches(stored: dict, cfg: dict) -> list:
    """``key: stored != requested`` for the RESUME_KEYS a stored run config has."""
    return [f"{k}: {stored[k]!r} != {cfg[k]!r}" for k in RESUME_KEYS
            if k in stored and k in cfg and not _same(stored[k], cfg[k])]


def _cfg_dict(args, strategy: str, name: str, seed: int, rr: float, budget: int, kwargs: dict) -> dict:
    return dict(strategy=strategy, label=name, seed=seed, n_seed=args.n_seed, budget=budget,
                n_rounds=args.rounds, replay_ratio=rr, retrain_epochs=args.retrain_epochs,
                start_epochs=args.start_epochs, recipe=args.recipe, swap_gate=args.swap_gate,
                pool_subsample=args.pool_subsample, beam_width=args.beam_width, strategy_kwargs=dict(kwargs))


def _stale_tuned(path: Path, tuned_config) -> bool:
    """True when an existing tuned run file was made with another tuned config (or is unreadable)."""
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return True
    return old.get("tuned_config") != tuned_config


def expand_arms(arms, tuned, with_defaults: bool = True):
    """Arm list under ``--tuned``: (name, strategy, kwargs, extra) per arm.

    Every arm with a chosen config also gets a ``<name>-default`` arm that runs
    its spec kwargs (no tuned config) in the same tag, so tuned vs default is
    compared at one protocol (replay mix, budget, seeds).
    """
    out = []
    for name, strategy, kwargs in arms:
        if tuned is None:
            out.append((name, strategy, kwargs, None))
            continue
        run_kw, extra = apply_tuned(name, strategy, kwargs, tuned)
        out.append((name, strategy, run_kw, extra))
        if extra["tuned"] and with_defaults:
            out.append((f"{name}-default", strategy, dict(kwargs),
                        {"tuned": False, "tuned_config": None, "default_of": name,
                         "untuned_reason": "default-config baseline of a tuned arm"}))
    return out


def build_jobs(arms, args, tuned, out_dir: Path, verbose: bool = False) -> list:
    """(SimulationConfig dict, run path, extra) for every run still to do.

    Existing run files are skipped, except a tuned file whose ``tuned_config``
    differs from the current tuned.json (re-tuned since): that one is re-run
    with a warning, since the file name does not carry the config. Any other
    existing file whose stored config differs from the requested protocol
    raises ``ProtocolMismatch`` (the file name does not carry n_rounds, epochs,
    beam width, ...); files made by other code (``code_version``) are warned about.
    """
    jobs, mismatched, other_code = [], [], []
    current_code = getattr(args, "code_version", None)
    for name, strategy, kwargs, extra in expand_arms(arms, tuned, getattr(args, "with_defaults", True)):
        if extra is not None:
            extra["tuned_source"] = str(args.tuned)
            if verbose:
                print(f"  {name}: " + (f"tuned config {extra['tuned_config']}" if extra["tuned"]
                                       else f"untuned ({extra.get('untuned_reason') or 'spec override'})"))
        is_tuned = bool(extra and extra["tuned"])
        for rr in args.replay_ratios:
            for b in args.budgets:
                for s in args.seeds:
                    path = run_path(out_dir, name, rr, b, s, tuned=is_tuned)
                    cfg = _cfg_dict(args, strategy, name, s, rr, b, kwargs)
                    if path.exists():
                        if not (is_tuned and _stale_tuned(path, extra["tuned_config"])):
                            try:
                                old = json.loads(path.read_text(encoding="utf-8"))
                            except (json.JSONDecodeError, OSError):
                                old = None
                            if not isinstance(old, dict):  # unreadable partial output: redo
                                jobs.append((cfg, path, extra))
                                continue
                            bad = config_mismatches(old.get("config") or {}, cfg)
                            if bad:
                                mismatched.append(f"{path.name} ({'; '.join(bad)})")
                            elif current_code and old.get("code_version") not in (None, current_code):
                                other_code.append(path.name)
                            continue
                        warnings.warn(f"{path.name} was run with another tuned config; re-running it with "
                                      f"{extra['tuned_config']}")
                    jobs.append((cfg, path, extra))
    if mismatched:
        raise ProtocolMismatch(f"{len(mismatched)} existing run file(s) in {out_dir} were produced with a "
                               f"different protocol: " + ", ".join(mismatched[:5])
                               + (" ..." if len(mismatched) > 5 else "")
                               + "; use a new --tag (or move the old results away)")
    if other_code:
        warnings.warn(f"{len(other_code)} existing run file(s) in {out_dir} were made by other code "
                      f"(code_version != {current_code}), e.g. {other_code[0]}; they are kept -- use a new --tag "
                      f"for a comparison within one code version")
    return jobs


def tuned_collisions(out_dir: Path) -> list:
    """Messages for (arm, rr, B, seed) that have both a tuned and an untuned run file in ``out_dir``.

    ``study_stats.summarize`` groups by (arm, rr, B) and seed, so the two would
    overwrite each other (the ``__tuned`` file sorts last and wins).
    """
    out = []
    for t in sorted(Path(out_dir).glob("*__tuned.json")):
        plain = t.with_name(t.name[: -len("__tuned.json")] + ".json")
        if plain.exists():
            out.append(f"{plain.name} and {t.name} are the same arm/rr/B/seed; the summary keeps only "
                       f"{t.name} -- move one of them out of {out_dir}")
    return out


def _pretrain(seed, n_seed, cache_dir, committee, start_epochs):
    import logging
    logging.basicConfig(level=logging.WARNING)
    from ecommerce_ner.simulation import GoldData, seed_set, start_model_dir, train_start_model
    data = GoldData.load()
    seeds = seed_set(data.pool, n_seed, seed)
    train_start_model(seeds, data.dev, start_model_dir(cache_dir, seed, n_seed), seed, epochs=start_epochs)
    if committee:
        train_start_model(seeds, data.dev, start_model_dir(cache_dir, seed, n_seed, 1), seed + 10_000,
                          epochs=start_epochs)
    return seed


def _run(cfg_dict, cache_dir, out_path, extra=None, code_version=None):
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("ecommerce_ner.simulation").setLevel(logging.INFO)
    from ecommerce_ner.simulation import GoldData, SimulationConfig, run_simulation
    cfg = SimulationConfig(**cfg_dict)
    # Tag the run JSON (code version, e.g. tuned flag + config) before it lands.
    res = run_simulation(cfg, GoldData.load(), Path(cache_dir), None)
    res.update(extra or {})
    res["code_version"] = code_version or code_fingerprint()
    tmp = Path(out_path).with_suffix(".partial")
    tmp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    return cfg.arm, cfg.seed, res["final_test_f"], res["auc_f"], res["wall_time_s"]


def mixed_groups(runs) -> list:
    """Messages for (arm, rr, B) groups whose runs differ in config (beyond the seed) or code version.

    ``study_stats.summarize`` pairs and averages such runs as if they were one arm.
    """
    groups = {}
    for r in runs:
        c = r.get("config", {})
        groups.setdefault((r.get("arm"), c.get("replay_ratio"), c.get("budget")), []).append(r)
    out = []
    for (arm, rr, b), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        cfgs = {json.dumps({k: r["config"].get(k) for k in RESUME_KEYS}, sort_keys=True) for r in rs}
        codes = {r.get("code_version") for r in rs}
        if len(cfgs) > 1:
            out.append(f"{arm} rr={rr} B={b}: runs with {len(cfgs)} different configs are summarized together")
        if len(codes) > 1:
            out.append(f"{arm} rr={rr} B={b}: runs from {len(codes)} code versions "
                       f"({', '.join(sorted(str(c) for c in codes))}) are summarized together")
    return out


def summarize(out_dir: Path, reference: str) -> None:
    from ecommerce_ner.study_stats import learning_curves, load_runs, markdown_table, summarize as summ
    for msg in tuned_collisions(out_dir):
        print(f"WARNING: {msg}")
    runs = load_runs(out_dir)
    if not runs:
        print(f"No results in {out_dir}")
        return
    for msg in mixed_groups(runs):
        print(f"WARNING: {msg}")
    rows = summ(runs, reference_arm=reference)
    table = markdown_table(rows, reference_arm=reference)
    (out_dir / "summary.json").write_text(json.dumps({"rows": rows, "curves": learning_curves(runs)}, indent=2))
    (out_dir / "summary.md").write_text(table + "\n")
    print(table)
    print(f"\nwrote {out_dir / 'summary.md'} and summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default=None, help='results subdirectory (default "main", or "tuned" with --tuned)')
    p.add_argument("--out-dir", default=str(ROOT / "data_processed" / "experiments" / "level2"))
    p.add_argument("--cache-dir", default=str(ROOT / "data_processed" / "experiments" / "start_models"))
    p.add_argument("--arms", nargs="+", default=None, help="arm specs (default: %s)" % " ".join(DEFAULT_ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--replay-ratios", nargs="+", type=float, default=[0.8],
                   help="old share of each retraining mix (0.8 = 20/80 new/old, the study's finding)")
    p.add_argument("--budgets", nargs="+", type=int, default=[50])
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--n-seed", type=int, default=100)
    p.add_argument("--retrain-epochs", type=int, default=8)
    p.add_argument("--start-epochs", type=int, default=15)
    p.add_argument("--recipe", choices=["incremental", "scratch"], default="incremental")
    p.add_argument("--swap-gate", action="store_true", help="keep the old model when dev F1 drops")
    p.add_argument("--pool-subsample", type=int, default=None)
    p.add_argument("--beam-width", type=int, default=4)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--reference", default="random", help="arm the paired tests compare against")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--tuned", nargs="?", const=str(DEFAULT_TUNED_PATH), default=None, metavar="TUNED_JSON",
                   help=f"run tunable arms with the configs in tuned.json (default path {DEFAULT_TUNED_PATH})")
    p.add_argument("--no-defaults", dest="with_defaults", action="store_false",
                   help="with --tuned: skip the <arm>-default baseline runs of the tuned arms")
    args = p.parse_args()
    if args.tag is None:
        args.tag = "tuned" if args.tuned else "main"
    if args.arms is None:
        args.arms = [a for a in DEFAULT_ARMS if not (args.tuned and a.startswith("ltr-fast"))]

    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(out_dir, args.reference)
        return

    arms = [parse_arm(a) for a in args.arms]
    tuned = load_tuned(args.tuned) if args.tuned else None
    if tuned is not None:
        for msg in check_tuned_protocol(tuned, args):
            print(f"WARNING (--tuned): {msg}")
    args.code_version = code_fingerprint()
    try:
        jobs = build_jobs(arms, args, tuned, out_dir, verbose=True)
    except ProtocolMismatch as exc:
        p.error(str(exc))
    for msg in tuned_collisions(out_dir):
        print(f"WARNING: {msg}")
    proto_path, proto = out_dir / "protocol.json", vars(args)
    if proto_path.exists():  # keep the previous invocation's protocol instead of overwriting it
        try:
            old = json.loads(proto_path.read_text())
        except (OSError, json.JSONDecodeError):
            old = {}
        relevant = lambda d: {k: v for k, v in d.items() if k not in _PROTOCOL_IGNORE}
        if relevant(old) != relevant(proto):
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(proto_path.stat().st_mtime))
            backup = out_dir / f"protocol_{stamp}.json"
            proto_path.replace(backup)
            print(f"protocol changed; previous protocol kept as {backup.name}")
    proto_path.write_text(json.dumps(proto, indent=2))
    print(f"{len(jobs)} runs to do ({args.workers} workers) -> {out_dir}")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        needs_committee = any(cfg["strategy"] == "committee" for cfg, _, _ in jobs)
        pre = [pool.submit(_pretrain, s, args.n_seed, args.cache_dir, needs_committee, args.start_epochs)
               for s in sorted({j[0]["seed"] for j in jobs})]
        for f in as_completed(pre):
            print(f"  start model ready for seed {f.result()}  ({time.time() - t0:.0f}s)", flush=True)
        futs = {pool.submit(_run, cfg, args.cache_dir, str(path), extra, args.code_version): cfg
                for cfg, path, extra in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            cfg = futs[f]
            try:
                arm, seed, final_f, auc, wall = f.result()
                print(f"  [{i}/{len(jobs)}] {arm} seed={seed} rr={cfg['replay_ratio']} B={cfg['budget']}: "
                      f"final F1={final_f:.4f} AUC={auc:.4f} ({wall:.0f}s, elapsed {time.time() - t0:.0f}s)",
                      flush=True)
            except Exception as exc:  # keep the sweep going; the run is retried on the next invocation
                print(f"  [{i}/{len(jobs)}] FAILED {cfg['label']} seed={cfg['seed']}: {exc!r}", flush=True)
    summarize(out_dir, args.reference)


if __name__ == "__main__":
    main()
