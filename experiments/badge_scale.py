#!/usr/bin/env python
"""BADGE vs random at scale: the study runner (design spec sections 5-6).

    ecommerce-ner experiment badge-scale timing           # one seed, one round per batch size, both backbones
    ecommerce-ner experiment badge-scale learning-curve   # random-only, 1k/5k/10k/25k/50k labels, one seed
    ecommerce-ner experiment badge-scale run --backbone spacy --batches 10000 --seeds 0 1 2 --workers 8
    ecommerce-ner experiment badge-scale-report           # tables and plots (experiments/badge_scale_report.py)

Everything reads the 9B-labelled splits written by ``scale-prep finalize``
(``--data-dir``, default data_processed/scale/labelled) and writes one JSON per run:

    <out-dir>/<tag>/<backbone>/b<batch>/<sampler>_seed<k>.json
    <out-dir>/<tag>/protocol.json        (previous protocols kept as protocol_<timestamp>.json)
    <out-dir>/<tag>/timing.json, learning_curve_<backbone>.json
    <cache-dir>/<backbone>/seed<k>_n<n_base>/   base models (shared by samplers and batch sizes)

``run`` is resumable at two levels: finished runs are skipped, partial runs continue from the
last finished round (spaCy: from a small checkpoint next to the run file; transformer: the
model is retrained from the stored labelled set). An existing run file whose stored config
differs from the requested protocol raises ``ProtocolMismatch`` (use a new ``--tag``).
Parallelism is across runs (one thread per worker); the base model of every seed is trained
first, in parallel, so runs of one seed never wait on each other's lock.

Cost control (spec 5.2 item 9): run ``timing`` first, then 10k batches on both backbones, then 5k,
then 1k. ``timing`` prints the projected cost of the full grid and flags cells that exceed a week
of the 4-GPU / 40-CPU allowance; those need an owner decision on the seed count (floor 6).
"""

import argparse
import dataclasses
import json
import logging
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, os.environ.get("BADGE_SCALE_THREADS", "1"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecommerce_ner import scale_study as ss  # noqa: E402

SCALE = ROOT / "data_processed" / "scale"
DEFAULT_SIZES = (1_000, 5_000, 10_000, 25_000, 50_000)
MIN_SEEDS = 6                                    # no cell drops below this (spec 5.2 item 9)

#: protocol.json keys that do not change results
_PROTOCOL_IGNORE = {"workers", "embed_slots", "seeds", "summarize_only", "cmd", "func", "max_cpus", "pool_limit_note", "samplers",
                    "batches"}


class ProtocolMismatch(ValueError):
    """An existing run file was produced with a different protocol than requested."""


def has_cuda() -> bool:
    """A GPU is visible (nvidia-smi), without touching torch/CUDA: the ``run`` parent must stay fork-safe."""
    import shutil
    import subprocess
    if not shutil.which("nvidia-smi"):
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def check_transformer_device(backbones: Sequence[str], gpu_id: Optional[int]) -> None:
    """The roberta-base backbone needs a GPU; refuse to silently train it on CPU (``--gpu-id -1`` forces CPU)."""
    if "transformer" in backbones and gpu_id is None and not has_cuda():
        sys.exit("the transformer backbone needs a GPU (none visible); pass --gpu-id -1 only for a tiny test model")


def run_path(out_dir: Path, backbone: str, batch: int, sampler: str, seed: int) -> Path:
    return Path(out_dir) / backbone / f"b{batch}" / f"{sampler}_seed{seed}.json"


def n_rounds(total: int, n_base: int, batch: int) -> int:
    return max(int(math.ceil((total - n_base) / batch)), 1)


def make_config(args: argparse.Namespace, backbone: str, sampler: str, seed: int, batch: int) -> ss.ScaleRunConfig:
    return ss.ScaleRunConfig(
        backbone=backbone, sampler=sampler, seed=seed, n_base=args.n_base, batch=batch,
        n_rounds=n_rounds(args.total, args.n_base, batch), epochs=args.epochs, patience=args.patience,
        learn_rate=args.learn_rate, dropout=args.dropout, train_batch_size=args.train_batch_size,
        trf_model=args.trf_model, trf_epochs=args.trf_epochs, trf_titles_per_step=args.trf_titles_per_step,
        trf_warmup=args.trf_warmup, embed_batch_size=args.embed_batch_size, embed_dtype=args.embed_dtype)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) < 1e-9
    return a == b


def config_mismatches(stored: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
    """``key: stored != requested`` for every config field the stored run has."""
    return [f"{k}: {stored[k]!r} != {cfg[k]!r}" for k in cfg if k in stored and not _same(stored[k], cfg[k])]


def build_jobs(args: argparse.Namespace, out_dir: Path) -> List[Tuple[Dict[str, Any], Path]]:
    """(config dict, run path) for every run still to do, seed-major, big batches first.

    Finished runs are skipped, partial ones are included (they resume). An existing file whose stored
    config differs from the requested one raises ``ProtocolMismatch``."""
    jobs: List[Tuple[Dict[str, Any], Path]] = []
    bad: List[str] = []
    for seed in args.seeds:
        for batch in sorted(args.batches, reverse=True):
            for sampler in args.samplers:
                cfg = dataclasses.asdict(make_config(args, args.backbone, sampler, seed, batch))
                path = run_path(out_dir, args.backbone, batch, sampler, seed)
                if path.exists():
                    try:
                        old = json.loads(path.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        old = None
                    if isinstance(old, dict):
                        mism = config_mismatches(old.get("config") or {}, cfg)
                        if mism:
                            bad.append(f"{path.name} ({'; '.join(mism)})")
                        elif old.get("complete"):
                            continue
                jobs.append((cfg, path))
    if bad:
        raise ProtocolMismatch(f"{len(bad)} existing run file(s) in {out_dir} were produced with a different "
                               f"protocol: " + ", ".join(bad[:5]) + (" ..." if len(bad) > 5 else "")
                               + "; use a new --tag (or move the old results away)")
    return jobs


def write_protocol(args: argparse.Namespace, out_dir: Path) -> None:
    proto_path, proto = out_dir / "protocol.json", {k: v for k, v in vars(args).items() if k != "func"}
    if proto_path.exists():
        try:
            old = json.loads(proto_path.read_text())
        except (OSError, json.JSONDecodeError):
            old = {}
        rel = lambda d: {k: v for k, v in d.items() if k not in _PROTOCOL_IGNORE}
        if rel(old) != rel(json.loads(json.dumps(proto))):
            stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(proto_path.stat().st_mtime))
            proto_path.replace(out_dir / f"protocol_{stamp}.json")
            print(f"protocol changed; previous protocol kept as protocol_{stamp}.json")
    proto_path.write_text(json.dumps(proto, indent=2, default=str))


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

def load_data(data_dir: str, pool_limit: int = 0) -> ss.ScaleData:
    return ss.load_scale_data(data_dir, pool_limit)


def worker_context():
    """Spawned workers. Forking is unsafe on a GPU node: thinc probes CUDA when spaCy is imported
    (``thinc.compat``: ``cupy.cuda.runtime.getDeviceCount()``), so this parent has already initialised CUDA and a
    forked worker dies with ``cudaErrorInitializationError`` (ada job 27356). The worker functions live in
    ``ecommerce_ner.scale_study`` so spawned workers can unpickle them even when this script runs via runpy
    (``ecommerce-ner experiment badge-scale``)."""
    return get_context("spawn")


def cmd_run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    check_transformer_device([args.backbone], args.gpu_id)
    if len(args.seeds) < MIN_SEEDS:
        print(f"WARNING: {len(args.seeds)} seeds < {MIN_SEEDS}: a paired Wilcoxon cannot reach p < 0.05 below 6 seeds")
    if args.workers > args.max_cpus:
        sys.exit(f"--workers {args.workers} exceeds --max-cpus {args.max_cpus} (the account's CPU cap)")
    try:
        jobs = build_jobs(args, out_dir)
    except ProtocolMismatch as exc:
        sys.exit(str(exc))
    write_protocol(args, out_dir)
    print(f"{len(jobs)} runs to do ({args.workers} workers, backbone {args.backbone}) -> {out_dir}")
    if not jobs:
        return
    cache_dir = str(Path(args.cache_dir))
    t0 = time.time()
    base_cfgs = {}
    for cfg, _ in jobs:
        base_cfgs.setdefault(cfg["seed"], cfg)
    ctx = worker_context()
    slots = ctx.BoundedSemaphore(args.embed_slots) if args.embed_slots else None
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=ss.init_worker,
                             initargs=(args.data_dir, args.pool_limit, slots)) as pool:
        for f in as_completed([pool.submit(ss.base_job, c, cache_dir, args.gpu_id) for c in base_cfgs.values()]):
            print(f"  base model ready for seed {f.result()} ({time.time() - t0:.0f}s)", flush=True)
        futs = {pool.submit(ss.run_job, cfg, str(path), cache_dir, args.gpu_id, args.device): (cfg, path)
                for cfg, path in jobs}
        failed = 0
        for i, f in enumerate(as_completed(futs), 1):
            cfg, path = futs[f]
            try:
                sampler, seed, batch, tl, ff, wall = f.result()
                print(f"  [{i}/{len(jobs)}] {sampler} seed={seed} b={batch}: test loss {tl:.4f} F1 {ff:.4f} "
                      f"({wall:.0f}s, elapsed {time.time() - t0:.0f}s)", flush=True)
            except Exception as exc:   # keep the sweep going; the run resumes on the next invocation
                failed += 1
                print(f"  [{i}/{len(jobs)}] FAILED {cfg['sampler']} seed={cfg['seed']} b={cfg['batch']}: {exc!r}",
                      flush=True)
    if failed:
        sys.exit(f"{failed} run(s) failed; re-run the same command to resume them")


# ---------------------------------------------------------------------------
# Timing and learning curve
# ---------------------------------------------------------------------------


def run_timing(args: argparse.Namespace, data: ss.ScaleData,
               measure: Callable[..., Dict[str, Any]] = ss.measure_round) -> Dict[str, Any]:
    """Measure one round per (backbone, batch size) for ``args.seed`` and project the full grid."""
    timings = []
    for backbone in args.backbones:
        for batch in sorted(args.batches, reverse=True):
            cfg = make_config(args, backbone, "badge", args.seed, batch)
            cfg = dataclasses.replace(cfg, n_rounds=1)
            bb = ss.make_backbone(cfg, args.gpu_id)
            bb.setup()
            t = measure(cfg, data, bb, Path(args.cache_dir), device=args.device)
            print(f"  {backbone} b={batch}: train {t['train_s']:.0f}s ({t['train_s_per_title'] * 1000:.2f} ms/title), "
                  f"embed {t['embed_s']:.0f}s, pick {t['pick_s']:.0f}s, eval {t['eval_s']:.0f}s", flush=True)
            timings.append(t)
    seeds = {"spacy": args.spacy_seeds, "transformer": args.trf_seeds}
    proj = ss.project_cost(timings, seeds, batches=sorted(args.batches, reverse=True), n_base=args.n_base,
                           total=args.total, pool_total=args.pool_total, week_fraction_limit=args.week_fraction)
    return {"timings": timings, "projection": proj, "seeds": seeds}


def print_projection(res: Dict[str, Any]) -> None:
    from rich.console import Console
    from rich.table import Table
    table = Table(title="projected cost of the full grid (BADGE + random)")
    for col in ("backbone", "batch", "sampler", "rounds", "seeds", "h/run", "total h", "unit", "needs sign-off"):
        table.add_column(col)
    for c in res["projection"]["cells"]:
        unit = "cpu" if "cpu_hours" in c else "gpu"
        table.add_row(c["backbone"], str(c["batch"]), str(c.get("sampler", "")), str(c.get("rounds", "")),
                      str(c["seeds"]), str(c.get("per_run_hours", "")), str(c[f"{unit}_hours"]), unit,
                      "YES" if c["needs_owner_signoff"] else "")
    Console().print(table)
    w = res["projection"]["weeks_at_full_allowance"]
    print(f"totals: {res['projection']['totals']}  =  {w['spacy_cpu']} weeks of the 40-CPU cap (spaCy), "
          f"{w['transformer_gpu']} weeks of the 4-GPU cap (transformer)")
    flagged = [c for c in res["projection"]["cells"] if c["needs_owner_signoff"]]
    if flagged:
        print("CELLS THAT NEED OWNER SIGN-OFF (report the projected cost and a proposed seed count first; "
              f"floor {MIN_SEEDS} seeds per cell): " + ", ".join(f"{c['backbone']}/b{c['batch']}" for c in flagged))


def cmd_timing(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    check_transformer_device(args.backbones, args.gpu_id)
    data = load_data(args.data_dir, args.pool_limit)
    res = run_timing(args, data)
    (out_dir / "timing.json").write_text(json.dumps(res, indent=2))
    print_projection(res)
    print(f"wrote {out_dir / 'timing.json'}")


def cmd_learning_curve(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir) / args.tag
    check_transformer_device(args.backbones, args.gpu_id)
    data = load_data(args.data_dir, args.pool_limit)
    for backbone in args.backbones:
        cfg = dataclasses.replace(make_config(args, backbone, "random", args.seed, max(args.sizes)), n_rounds=0)
        bb = ss.make_backbone(cfg, args.gpu_id)
        bb.setup()
        res = ss.learning_curve(cfg, data, bb, args.sizes, out_dir / f"learning_curve_{backbone}.json")
        for p in res["points"]:
            print(f"  {backbone} n={p['labels']}: test loss {p['test_loss']:.4f}  F1 {p['test']['ents_f']:.4f}  "
                  f"train loss {p['train_loss']:.4f}  ({p['time_train_s']:.0f}s)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tag", default="main", help="results subdirectory under --out-dir")
    p.add_argument("--out-dir", default=str(SCALE / "runs"))
    p.add_argument("--cache-dir", default=str(SCALE / "base_models"),
                   help="base-model cache (use node-local /ssd_scratch on the cluster: 500 MB per transformer seed)")
    p.add_argument("--data-dir", default=str(SCALE / "labelled"), help="labelled_{pool,dev,test}.jsonl from scale-prep")
    p.add_argument("--pool-limit", type=int, default=0, help="smoke tests only: use the first N pool titles")
    p.add_argument("--gpu-id", type=int, default=None, help="GPU for the transformer (default: 0 if CUDA else CPU)")
    p.add_argument("--device", default=None, help="k-means++ device (default: cuda if available, else cpu)")
    p.add_argument("--n-base", type=int, default=50_000)
    p.add_argument("--total", type=int, default=100_000, help="labels at the end of every run (equal budget)")
    p.add_argument("--epochs", type=int, default=10, help="spaCy max epochs per (re)train")
    p.add_argument("--patience", type=int, default=2, help="spaCy early-stopping patience on 5k-dev F1")
    p.add_argument("--learn-rate", type=float, default=0.001)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--train-batch-size", type=int, default=128)
    p.add_argument("--trf-model", default="roberta-base")
    p.add_argument("--trf-epochs", type=float, default=3.0)
    p.add_argument("--trf-titles-per-step", type=int, default=50)
    p.add_argument("--trf-warmup", type=int, default=200)
    p.add_argument("--embed-batch-size", type=int, default=256)
    p.add_argument("--embed-dtype", default=None, choices=[None, "float32", "float16"])


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run the grid for one backbone")
    add_common(p)
    p.add_argument("--backbone", choices=ss.BACKBONES, default="spacy")
    p.add_argument("--batches", type=int, nargs="+", default=[10_000], help="batch sizes (10000 5000 1000)")
    p.add_argument("--samplers", nargs="+", choices=ss.SAMPLERS, default=list(ss.SAMPLERS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(MIN_SEEDS)))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-cpus", type=int, default=40)
    p.add_argument("--embed-slots", type=int, default=0,
                   help="at most this many workers hold a BADGE embedding matrix at once (0 = no limit); spaCy: "
                        "~2 GB each on top of ~2.9 GB per worker, so 7 workers + 2 slots fit a 30 GB job")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("timing", help="one seed, one round per batch size, both backbones; projected grid cost")
    add_common(p)
    p.add_argument("--backbones", nargs="+", choices=ss.BACKBONES, default=list(ss.BACKBONES))
    p.add_argument("--batches", type=int, nargs="+", default=[10_000, 5_000, 1_000])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--spacy-seeds", type=int, default=20)
    p.add_argument("--trf-seeds", type=int, default=6)
    p.add_argument("--pool-total", type=int, default=None, help="project with this pool size (default: measured)")
    p.add_argument("--week-fraction", type=float, default=1.0, help="flag cells above this fraction of a week")
    p.set_defaults(func=cmd_timing)

    p = sub.add_parser("learning-curve", help="random-only learning curve")
    add_common(p)
    p.add_argument("--backbones", nargs="+", choices=ss.BACKBONES, default=["spacy"])
    p.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_learning_curve)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
