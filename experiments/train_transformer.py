#!/usr/bin/env python
"""Transformer-backbone NER (plan Phase 4, optional item): roberta-base + ner.

Trains ``configs/transformer_ner.cfg`` on the GPU with ``spacy train``'s Python
API, evaluates on the gold test set(s) with ``evaluation.evaluate_detailed``
(same scorer, token snapping and demand weights as the study) and compares
with the CNN model (``models/ner_gold``, en_core_web_sm tok2vec + ner).

Runs (results merged into ``data_processed/experiments/transformer/result.json``):

    # full gold_train (6,195 titles) -> models/ner_trf_gold
    python experiments/train_transformer.py full

    # low-label point: the 400-title seeded subset of gold_train the study's
    # harness would draw (simulation.seed_set), transformer AND CNN on the
    # same titles, so the gap at the AL-regime label count is paired
    python experiments/train_transformer.py lowlabel --n 400 --seeds 0

    # re-score a saved model / the CNN reference only
    python experiments/train_transformer.py evaluate --model models/ner_trf_gold
    python experiments/train_transformer.py cnn-reference

Environment: this needs the separate ``.venv-trf`` (spacy-transformers + CUDA
torch); the shared ``.venv`` is left untouched because spacy-transformers pins
transformers/torch. Built with uv (the repo's venvs are uv-managed)::

    uv venv --python 3.12 .venv-trf
    UV_HTTP_TIMEOUT=300 uv pip install --python .venv-trf/bin/python \\
        torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
    uv pip install --python .venv-trf/bin/python -e . spacy==3.8.15 thinc==8.3.13 \\
        spacy-transformers pytest \\
        https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

GPU: an RTX 4050 Laptop (6 GB) fits roberta-base with fp16 mixed precision,
padded batches of 2000 tokens and 2-way gradient accumulation (the config's
defaults); ``--transformer distilroberta-base`` is the fallback for smaller cards.
"""

import argparse
import json
import logging
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import spacy  # noqa: E402
from spacy.tokens import DocBin  # noqa: E402

from ecommerce_ner.evaluation import (  # noqa: E402
    STRAT_SPLIT, evaluate_detailed, gold_split_exists, load_gold_split,
)
from ecommerce_ner.config import PipelineConfig  # noqa: E402
from ecommerce_ner.model import EcommerceNERModel  # noqa: E402

logger = logging.getLogger("train_transformer")

CONFIG = ROOT / "configs" / "transformer_ner.cfg"
GOLD = ROOT / "data_processed" / "gold"
OUT = ROOT / "data_processed" / "experiments" / "transformer"
RESULT = OUT / "result.json"
LABELS = OUT / "ner_labels.json"
TRF_MODEL = ROOT / "models" / "ner_trf_gold"
CNN_MODEL = ROOT / "models" / "ner_gold"

# Step schedules. Full: ~120 padded batches / epoch -> 3000 steps ~ 25 epochs.
# Low-label (400 titles, ~8 batches / epoch): more epochs, shorter warm-up,
# patience in steps so a plateau stops it.
FULL_SCHEDULE = {"max_steps": 3000, "eval_frequency": 100, "warmup_steps": 200, "patience": 1000}
LOW_SCHEDULE = {"max_steps": 800, "eval_frequency": 25, "warmup_steps": 50, "patience": 300}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def subset_docbin(items: Sequence[Dict[str, Any]], src: Path, dst: Path) -> Path:
    """Write the docs of ``src`` (a gold DocBin) whose text is in ``items``.

    Taken from the .spacy file rather than re-converted from JSON so the subset
    keeps the gold finalizer's token-expanded spans (~8% of gold spans sit
    inside one tokenizer token).
    """
    nlp = spacy.blank("en")
    want = {it["text"] for it in items}
    docs = [d for d in DocBin().from_disk(src).get_docs(nlp.vocab) if d.text in want]
    if len(docs) != len(want):
        logger.warning("subset: %d of %d titles found in %s", len(docs), len(want), src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    DocBin(docs=docs, store_user_data=False).to_disk(dst)
    return dst


def taxonomy_labels(config_path: Path = CONFIG) -> List[str]:
    """The ``[taxonomy] labels`` list of the config (must equal EntityTaxonomy's)."""
    labels = list(spacy.util.load_config(config_path, interpolate=False)["taxonomy"]["labels"])
    expected = PipelineConfig().taxonomy.all_labels
    if set(labels) != set(expected):
        raise ValueError(f"{config_path} [taxonomy] labels {labels} != EntityTaxonomy {expected}")
    return labels


def ner_move_table(labels: Sequence[str]) -> Dict[str, Dict[str, int]]:
    """BILUO move table (``spacy init labels`` format) for ``labels``.

    Keys are BiluoPushDown move ids (1 BEGIN, 2 IN, 3 LAST, 4 UNIT, 5 OUT);
    the "" label under UNIT / OUT is the outside move, as in
    ``BiluoPushDown.get_actions``.
    """
    per = {lab: 1 for lab in labels}
    return {"1": dict(per), "2": dict(per), "3": dict(per), "4": {**per, "": 1}, "5": {"": 1}}


def write_label_file(dst: Path = LABELS, config_path: Path = CONFIG) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(ner_move_table(taxonomy_labels(config_path)), indent=2))
    return dst


def demand_weights() -> Optional[Dict[str, float]]:
    """The study's demand weights (simulation.GoldData.demand), if the record cache exists."""
    try:
        from ecommerce_ner.simulation import GoldData
        return GoldData.load(GOLD).demand()
    except Exception as exc:  # record cache missing: demand-weighted F1 = micro F1
        logger.warning("demand weights unavailable (%s); using uniform weights", exc)
        return None


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_model(path: Path, demand: Optional[Dict[str, float]], gpu: bool) -> Dict[str, Any]:
    """evaluate_detailed on gold_test and (if present) gold_test_strat, plus throughput."""
    if gpu:
        spacy.require_gpu(0)
    else:
        spacy.require_cpu()
    model = EcommerceNERModel.load(path)
    out: Dict[str, Any] = {"model": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)}
    splits = ["test"] + ([STRAT_SPLIT] if gold_split_exists(STRAT_SPLIT, GOLD) else [])
    for split in splits:
        items = load_gold_split(split, GOLD)
        t0 = time.time()
        out[split] = evaluate_detailed(model, items, demand=demand)
        out[split]["predict_seconds"] = round(time.time() - t0, 2)
        logger.info("%s on gold_%s: micro F1 %.4f macro F1 %.4f", path.name, split,
                    out[split]["ents_f"], out[split]["macro_f"])
    return out


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def gpu_info() -> Dict[str, Any]:
    import torch
    if not torch.cuda.is_available():
        return {"cuda": False}
    p = torch.cuda.get_device_properties(0)
    return {"cuda": True, "device": p.name, "total_mb": round(p.total_memory / 2**20),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda}


def train_transformer(train: Path, dev: Path, out_dir: Path, schedule: Dict[str, int],
                      transformer: str, seed: int) -> Dict[str, Any]:
    """``spacy train`` on GPU 0; returns timing / memory / best dev score."""
    import torch
    from spacy.cli.train import train as spacy_train

    overrides = {
        "paths.train": str(train), "paths.dev": str(dev), "paths.transformer": transformer,
        "paths.ner_labels": str(write_label_file()),
        "system.seed": seed,
        "training.max_steps": schedule["max_steps"],
        "training.eval_frequency": schedule["eval_frequency"],
        "training.patience": schedule["patience"],
        "training.optimizer.learn_rate.warmup_steps": schedule["warmup_steps"],
    }
    if out_dir.exists():
        shutil.rmtree(out_dir)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    spacy_train(CONFIG, out_dir, use_gpu=0, overrides=overrides)
    seconds = time.time() - t0
    shutil.rmtree(out_dir / "model-last", ignore_errors=True)  # keep only the best checkpoint
    meta = json.loads((out_dir / "model-best" / "meta.json").read_text())
    return {
        "train_seconds": round(seconds, 1),
        "gpu_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20),
        "gpu_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20),
        "best_dev": {k: meta.get("performance", {}).get(k) for k in ("ents_f", "ents_p", "ents_r")},
        "schedule": schedule, "transformer": transformer, "seed": seed,
    }


def train_cnn(items: Sequence[Dict[str, Any]], out_dir: Path, seed: int) -> Dict[str, Any]:
    """The study's start-model recipe (en_core_web_sm + ner, 15 epochs) on CPU."""
    from ecommerce_ner.simulation import train_start_model
    t0 = time.time()
    train_start_model(items, load_gold_split("dev", GOLD), out_dir, seed)
    return {"train_seconds": round(time.time() - t0, 1), "seed": seed, "recipe": "simulation.train_start_model"}


# ---------------------------------------------------------------------------
# Result file
# ---------------------------------------------------------------------------


def update_result(key: str, value: Dict[str, Any]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads(RESULT.read_text()) if RESULT.exists() else {"runs": {}}
    res["runs"][key] = value
    res["environment"] = environment()
    res["comparison"] = compare(res["runs"])
    tmp = RESULT.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, RESULT)
    logger.info("wrote %s [%s]", RESULT, key)


def environment() -> Dict[str, Any]:
    import importlib.metadata as md
    env = {"python": platform.python_version()}
    for pkg in ("spacy", "thinc", "spacy-transformers", "transformers", "torch", "cupy-cuda12x", "numpy"):
        try:
            env[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    try:
        env["gpu"] = gpu_info()
    except Exception:
        pass
    return env


def _row(run: Dict[str, Any], split: str) -> Optional[Dict[str, float]]:
    m = run.get("eval", {}).get(split)
    return None if m is None else {"micro_f": m["ents_f"], "macro_f": m["macro_f"],
                                   "category_f_std": m["category_f_std"], "demand_weighted_f": m["demand_weighted_f"]}


def compare(runs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Transformer minus CNN deltas for every (trf, cnn) pair trained on the same titles."""
    pairs = [("trf_full", "cnn_full")] + [(k, "cnn" + k[3:]) for k in runs if k.startswith("trf_n")]
    out: Dict[str, Any] = {}
    for trf, cnn in pairs:
        if trf not in runs or cnn not in runs:
            continue
        for split in ("test", STRAT_SPLIT):
            a, b = _row(runs[trf], split), _row(runs[cnn], split)
            if a and b:
                out[f"{trf}_vs_{cnn}/{split}"] = {
                    "trf": a, "cnn": b, "delta": {k: round(a[k] - b[k], 4) for k in a}}
    return out


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_full(args: argparse.Namespace) -> None:
    demand = demand_weights()
    run_dir = OUT / "runs" / "full"
    info = train_transformer(GOLD / "gold_train.spacy", GOLD / "gold_dev.spacy", run_dir,
                             dict(FULL_SCHEDULE, max_steps=args.max_steps or FULL_SCHEDULE["max_steps"]),
                             args.transformer, args.seed)
    if TRF_MODEL.exists():
        shutil.rmtree(TRF_MODEL)
    shutil.move(str(run_dir / "model-best"), str(TRF_MODEL))
    # ner_metadata.json as EcommerceNERModel.save writes it, so the dir is a drop-in model
    (TRF_MODEL / "ner_metadata.json").write_text(json.dumps({
        "labels": PipelineConfig().taxonomy.all_labels, "pipe_names": ["ner"],
        "metadata": {"backbone": args.transformer, "config": str(CONFIG.relative_to(ROOT)),
                     "train_samples": len(load_gold_split("train", GOLD)), **info}}, indent=2))
    info["n_train"] = len(load_gold_split("train", GOLD))
    info["eval"] = evaluate_model(TRF_MODEL, demand, gpu=True)
    update_result("trf_full", info)
    if args.with_cnn:
        cmd_cnn_reference(args, demand)


def cmd_cnn_reference(args: argparse.Namespace, demand: Optional[Dict[str, float]] = None) -> None:
    demand = demand if demand is not None else demand_weights()
    meta = json.loads((CNN_MODEL / "ner_metadata.json").read_text())["metadata"]
    update_result("cnn_full", {"n_train": meta.get("train_samples"), "eval": evaluate_model(CNN_MODEL, demand, gpu=False)})


def cmd_lowlabel(args: argparse.Namespace) -> None:
    from ecommerce_ner.simulation import seed_set
    demand = demand_weights()
    pool = load_gold_split("train", GOLD)
    for seed in args.seeds:
        items = seed_set(pool, args.n, seed)
        tag = f"n{args.n}_seed{seed}"
        run_dir = OUT / "runs" / tag
        if not args.skip_trf:
            train = subset_docbin(items, GOLD / "gold_train.spacy", run_dir / "train.spacy")
            info = train_transformer(train, GOLD / "gold_dev.spacy", run_dir / "trf",
                                     dict(LOW_SCHEDULE, max_steps=args.max_steps or LOW_SCHEDULE["max_steps"]),
                                     args.transformer, seed)
            info["n_train"] = len(items)
            info["eval"] = evaluate_model(run_dir / "trf" / "model-best", demand, gpu=True)
            update_result(f"trf_{tag}", info)
            if not args.keep_models:
                shutil.rmtree(run_dir / "trf" / "model-best")
        if not args.skip_cnn:
            cnn_dir = run_dir / "cnn"
            info = train_cnn(items, cnn_dir, seed)
            info["n_train"] = len(items)
            info["eval"] = evaluate_model(cnn_dir, demand, gpu=False)
            update_result(f"cnn_{tag}", info)


def cmd_evaluate(args: argparse.Namespace) -> None:
    path = Path(args.model).resolve()
    update_result(args.key or f"eval_{path.name}",
                  {"eval": evaluate_model(path, demand_weights(), gpu=not args.cpu)})


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--transformer", default="roberta-base", help="HF model name (distilroberta-base for <6 GB)")
        p.add_argument("--max-steps", type=int, default=0, help="override the schedule's max_steps")

    p = sub.add_parser("full", help="train on all of gold_train -> models/ner_trf_gold")
    common(p)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-cnn", dest="with_cnn", action="store_false", help="skip re-scoring models/ner_gold")
    p.set_defaults(func=cmd_full)

    p = sub.add_parser("lowlabel", help="seeded n-title subset: transformer and CNN on the same titles")
    common(p)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--skip-trf", action="store_true")
    p.add_argument("--skip-cnn", action="store_true")
    p.add_argument("--keep-models", action="store_true", help="keep the low-label transformer checkpoint (~0.5 GB)")
    p.set_defaults(func=cmd_lowlabel)

    p = sub.add_parser("cnn-reference", help="score models/ner_gold with the same evaluation")
    p.set_defaults(func=cmd_cnn_reference)

    p = sub.add_parser("evaluate", help="score a saved model directory")
    p.add_argument("--model", required=True)
    p.add_argument("--key", default=None, help="result.json run key (default eval_<dirname>)")
    p.add_argument("--cpu", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
