"""BADGE vs random at scale: study data, backbones, one run (design spec section 6, steps 6-7).

One *run* is (backbone, sampler, seed, batch): a random ``n_base`` base set per
seed, a base model trained on it from scratch, then ``n_rounds`` rounds in which
the sampler picks ``batch`` more titles from the 9B-labelled pool, their labels
are revealed, and the model is retrained FROM SCRATCH on all labelled data
(blank ``en`` + fresh 5-label NER for spaCy, fresh head on the pretrained
roberta-base for the transformer, never a fine-tune of the previous round).
After every round it logs

* ``train_loss``  mean per-title NER oracle loss on the labelled set, eval mode;
* ``test_loss``   the same on the fixed test set, eval mode;
* ``test``        ``evaluation.evaluate_detailed`` (micro/macro/per-label F1 and,
  because test items carry their sub-category as ``category``, per sub-category);
* ``selected``    what was picked (sub-category counts, near-duplicate rate).

BADGE and random of one seed share base set, base model (cached), test set, dev
set, recipe and annotator; round-r picks are seeded with ``seed * 1000 + r`` for
both samplers. Runs checkpoint their JSON after every round and resume.
"""

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import resource
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
TRANSFORMER_CONFIG = ROOT / "configs" / "transformer_ner.cfg"
BASE_MARKER = "base_model.json"
SAMPLERS = ("badge", "random")
BACKBONES = ("spacy", "transformer")
CPU_HOURS_PER_WEEK = 40 * 24 * 7        # the account's 40-CPU cap for a week
GPU_HOURS_PER_WEEK = 4 * 24 * 7         # 4 GPUs for a week


# ---------------------------------------------------------------------------
# Config / data
# ---------------------------------------------------------------------------


@dataclass
class ScaleRunConfig:
    """One run. Everything that changes results is a field (the resume key)."""
    backbone: str = "spacy"
    sampler: str = "badge"
    seed: int = 0
    n_base: int = 50_000
    batch: int = 10_000
    n_rounds: int = 5
    # spaCy recipe (plan decision D2)
    epochs: int = 10
    patience: int = 2
    learn_rate: float = 0.001
    dropout: float = 0.2
    train_batch_size: int = 128
    # transformer recipe
    trf_model: str = "roberta-base"
    trf_epochs: float = 3.0
    trf_titles_per_step: int = 50
    trf_warmup: int = 200
    # BADGE embedding
    embed_batch_size: int = 256
    embed_dtype: Optional[str] = None      # default: float32 (spaCy), float16 (transformer; 8k dims x 440k titles)

    def __post_init__(self) -> None:
        if self.backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}")
        if self.sampler not in SAMPLERS:
            raise ValueError(f"sampler must be one of {SAMPLERS}")

    @property
    def dtype(self) -> str:
        return self.embed_dtype or ("float16" if self.backbone == "transformer" else "float32")

    def base_spec(self) -> Dict[str, Any]:
        """The fields that define the base model (shared by samplers and batch sizes)."""
        keys = ["backbone", "seed", "n_base", "epochs", "patience", "learn_rate", "dropout", "train_batch_size"]
        if self.backbone == "transformer":
            keys += ["trf_model", "trf_epochs", "trf_titles_per_step", "trf_warmup"]
        return {k: getattr(self, k) for k in keys}


#: the fields of a labelled row the study reads (training, evaluation, strata, run bookkeeping)
STUDY_FIELDS = ("parent_asin", "text", "entities", "category", "subcategory", "subcategory_l2")


def slim_row(r: Dict[str, Any]) -> Dict[str, Any]:
    """A labelled row reduced to ``STUDY_FIELDS``: entities as ``(start, end, label)`` tuples, repeated strings
    interned."""
    row = {k: r.get(k) for k in STUDY_FIELDS}
    row["entities"] = [(int(e[0]), int(e[1]), sys.intern(str(e[2]))) for e in r.get("entities") or []]
    for k in ("category", "subcategory", "subcategory_l2"):
        if isinstance(row[k], str):
            row[k] = sys.intern(row[k])
    return row


def load_slim(labelled_dir: Union[str, Path], split: str) -> List[Dict[str, Any]]:
    """``labelled_<split>.jsonl`` as slim rows, slimmed line by line. Every spawned worker holds its own copy of
    the ~485k-title pool: full rows took 1.9 GB per worker, which with the BADGE embeddings (2.3 GB per spaCy
    worker) overflowed a 30 GB job on ada. Parsing all full rows first and slimming afterwards does not help, the
    freed full rows stay in the allocator."""
    with open(Path(labelled_dir) / f"labelled_{split}.jsonl", encoding="utf-8") as f:
        return [slim_row(json.loads(line)) for line in f if line.strip()]


@dataclass
class ScaleData:
    """The study's three splits as Studio-schema rows (``entities`` = [[s, e, label]], ``subcategory``)."""
    pool: List[Dict[str, Any]]
    dev: List[Dict[str, Any]]
    test: List[Dict[str, Any]]

    @classmethod
    def load(cls, labelled_dir: Path) -> "ScaleData":
        return cls(*(load_slim(labelled_dir, name) for name in ("pool", "dev", "test")))

    def __post_init__(self) -> None:
        seen = {}
        for name, part in (("test", self.test), ("dev", self.dev), ("pool", self.pool)):
            for r in part:
                from ecommerce_ner.scale_data import normalise_title
                for key in (r["parent_asin"], "t:" + normalise_title(r["text"])):
                    if key in seen and seen[key] != name:
                        raise ValueError(f"{key!r} is in both {seen[key]} and {name}: splits must be disjoint")
                    seen[key] = name

    @property
    def fingerprint(self) -> str:
        h = hashlib.sha1()
        for part in (self.pool, self.dev, self.test):
            h.update(str(len(part)).encode())
            for r in part:
                h.update(r["parent_asin"].encode())
        return h.hexdigest()[:12]

    def eval_items(self, items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Copies with ``category`` = sub-category, so ``evaluate_detailed`` reports per sub-category."""
        return [dict(r, category=r.get("subcategory") or "uncategorised") for r in items]


def base_set(pool: Sequence[Dict[str, Any]], n_base: int, seed: int) -> List[int]:
    """Pool indices of the seed's random base set."""
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.permutation(len(pool))[:n_base]]


# ---------------------------------------------------------------------------
# Backbones
# ---------------------------------------------------------------------------


def transformer_schedule(n_train: int, epochs: float = 3.0, titles_per_step: int = 50, warmup: int = 200) -> Dict[str, int]:
    """Step schedule for ``configs/transformer_ner.cfg``: ``epochs`` passes at ~``titles_per_step`` titles per
    optimiser step; evaluate about ten times; patience = three evaluations. ``spacy train`` only evaluates at
    multiples of ``eval_frequency``, so ``max_steps`` is rounded up to one (the last step is evaluated)."""
    steps = max(int(math.ceil(epochs * n_train / titles_per_step)), 50)
    eval_frequency = max(100, steps // 10)
    max_steps = int(math.ceil(steps / eval_frequency)) * eval_frequency
    return {"max_steps": max_steps, "eval_frequency": eval_frequency, "patience": 3 * eval_frequency,
            "warmup_steps": min(warmup, max(max_steps // 10, 1))}


def ner_move_table(labels: Sequence[str]) -> Dict[str, Dict[str, int]]:
    """BILUO move table in ``spacy init labels`` format (the "" label under UNIT / OUT is the O move)."""
    per = {lab: 1 for lab in labels}
    return {"1": dict(per), "2": dict(per), "3": dict(per), "4": {**per, "": 1}, "5": {"": 1}}


class SpacyBackbone:
    """spaCy CNN NER: blank ``en`` + fresh 5-label NER, trained on CPU."""

    name = "spacy"

    def __init__(self, cfg: ScaleRunConfig):
        self.cfg = cfg

    def setup(self) -> None:
        import spacy
        spacy.require_cpu()

    def train(self, items: Sequence[Dict[str, Any]], dev: Sequence[Dict[str, Any]], workdir: Path,
              seed: int) -> Tuple[Any, Dict[str, Any]]:
        from ecommerce_ner.badge_fast import make_examples
        from ecommerce_ner.config import PipelineConfig
        from ecommerce_ner.model import EcommerceNERModel
        from ecommerce_ner.trainer import EcommerceNERTrainer
        c = self.cfg
        pcfg = PipelineConfig(output_dir=workdir / "data", models_dir=workdir / "models",
                              latest_model_dir=workdir / "models" / "latest", random_seed=seed,
                              batch_size=c.train_batch_size, n_epochs=c.epochs, patience=c.patience,
                              dropout=c.dropout, learn_rate=c.learn_rate)
        trainer = EcommerceNERTrainer(pcfg)
        t0 = time.time()
        import spacy
        spacy.util.fix_random_seed(seed)   # weight init is random: seed before initialize() for reproducible runs
        model = EcommerceNERModel.create_blank(pcfg)
        # A blank NER only knows the B/I/L/U moves of the labels added so far; initialize() registers the O
        # move and the weights (trainer.train would otherwise fail with E022). Labels are all added already.
        model.nlp.initialize(lambda: make_examples(model.nlp, items[:2000]))
        model, res = trainer.train(list(items), val_data=list(dev), model=model,
                                   n_epochs=c.epochs, learn_rate=c.learn_rate, dropout=c.dropout,
                                   output_dir=workdir / "best", seed=seed)
        shutil.rmtree(workdir / "best", ignore_errors=True)
        return model.nlp, {"epochs_run": len(res["history"]), "dev_f": res["best_f1"],
                           "train_seconds": round(time.time() - t0, 1), "n_train": len(items)}

    def save(self, nlp, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        nlp.to_disk(path)

    def load(self, path: Path):
        import spacy
        return spacy.load(path)


class TransformerBackbone:
    """roberta-base NER via ``configs/transformer_ner.cfg`` and ``spacy train``.

    ``gpu_id`` -1 trains on CPU (only sensible with a tiny ``trf_model`` in tests)."""

    name = "transformer"

    def __init__(self, cfg: ScaleRunConfig, gpu_id: Optional[int] = None):
        self.cfg = cfg
        if gpu_id is None:
            try:
                import torch
                gpu_id = 0 if torch.cuda.is_available() else -1
            except ImportError:
                gpu_id = -1
        self.gpu_id = gpu_id

    def setup(self) -> None:
        import spacy
        if self.gpu_id >= 0:
            spacy.require_gpu(self.gpu_id)
        else:
            spacy.require_cpu()

    def overrides(self, n_train: int, seed: int, train: Path, dev: Path, labels: Path) -> Dict[str, Any]:
        c = self.cfg
        sch = transformer_schedule(n_train, c.trf_epochs, c.trf_titles_per_step, c.trf_warmup)
        ov = {
            "paths.train": str(train), "paths.dev": str(dev), "paths.transformer": c.trf_model,
            "paths.ner_labels": str(labels), "system.seed": seed,
            "training.max_steps": sch["max_steps"], "training.eval_frequency": sch["eval_frequency"],
            "training.patience": sch["patience"], "training.optimizer.learn_rate.warmup_steps": sch["warmup_steps"],
        }
        if self.gpu_id < 0:   # fp16 autocast / grad scaling need a CUDA device (CPU is for tests only)
            ov["components.ner.model.tok2vec.mixed_precision"] = False
        return ov

    def train(self, items: Sequence[Dict[str, Any]], dev: Sequence[Dict[str, Any]], workdir: Path,
              seed: int) -> Tuple[Any, Dict[str, Any]]:
        import spacy
        from spacy.cli.train import train as spacy_train
        from spacy.tokens import DocBin
        from ecommerce_ner.badge_fast import make_examples
        from ecommerce_ner.config import PipelineConfig
        workdir.mkdir(parents=True, exist_ok=True)
        blank = spacy.blank("en")
        for name, part in (("train", items), ("dev", dev)):
            DocBin(docs=[ex.reference for ex in make_examples(blank, part)], store_user_data=False).to_disk(
                workdir / f"{name}.spacy")
        labels = workdir / "ner_labels.json"
        labels.write_text(json.dumps(ner_move_table(PipelineConfig().taxonomy.all_labels)))
        out = workdir / "trf"
        ov = self.overrides(len(items), seed, workdir / "train.spacy", workdir / "dev.spacy", labels)
        t0 = time.time()
        spacy_train(TRANSFORMER_CONFIG, out, use_gpu=self.gpu_id, overrides=ov)
        meta = json.loads((out / "model-best" / "meta.json").read_text())
        nlp = spacy.load(out / "model-best")
        shutil.rmtree(out, ignore_errors=True)
        for f in ("train.spacy", "dev.spacy"):
            (workdir / f).unlink(missing_ok=True)
        return nlp, {"epochs_run": None, "steps": ov["training.max_steps"],
                     "dev_f": meta.get("performance", {}).get("ents_f"),
                     "train_seconds": round(time.time() - t0, 1), "n_train": len(items)}

    def save(self, nlp, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        nlp.to_disk(path)

    def load(self, path: Path):
        import spacy
        return spacy.load(path)


def make_backbone(cfg: ScaleRunConfig, gpu_id: Optional[int] = None):
    return SpacyBackbone(cfg) if cfg.backbone == "spacy" else TransformerBackbone(cfg, gpu_id)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def subcat_l2(item: Dict[str, Any]) -> str:
    """Level-2 sub-category of a labelled item; derived from the level-3 ``subcategory``
    (``"<level 2> > <level 3>"``) when ``subcategory_l2`` was not recorded."""
    if item.get("subcategory_l2"):
        return item["subcategory_l2"]
    return (item.get("subcategory") or "uncategorised").split(" > ")[0]


def per_group_prf(per_doc: Sequence[Dict[str, Any]], groups: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Entity P/R/F per group from ``evaluate_detailed(per_doc=True)`` counts (``groups`` aligned with them)."""
    acc: Dict[str, List[int]] = {}
    for d, g in zip(per_doc, groups):
        a = acc.setdefault(g, [0, 0, 0, 0])
        a[0] += d["tp"]; a[1] += d["fp"]; a[2] += d["fn"]; a[3] += 1
    from ecommerce_ner.evaluation import _prf
    return {g: {**_prf(tp, fp, fn), "n_docs": n} for g, (tp, fp, fn, n) in sorted(acc.items())}


def evaluate_model(nlp, data: ScaleData, labelled: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Train loss, test loss and detailed test metrics (per label / sub-category) of ``nlp``."""
    from ecommerce_ner.badge_fast import make_examples, ner_oracle_loss
    from ecommerce_ner.evaluation import evaluate_detailed
    from ecommerce_ner.model import EcommerceNERModel
    t0 = time.time()
    test_items = data.eval_items(data.test)
    train_loss = ner_oracle_loss(nlp, make_examples(nlp, labelled))
    test_loss = ner_oracle_loss(nlp, make_examples(nlp, test_items))
    test = evaluate_detailed(EcommerceNERModel(nlp=nlp), test_items, per_doc=True)
    test["per_category"] = {k: {kk: vv for kk, vv in v.items() if kk in ("f", "p", "r", "n_docs")}
                            for k, v in test["per_category"].items()}
    test["per_category_l2"] = per_group_prf(test.pop("per_doc"), [subcat_l2(r) for r in test_items])
    return {"train_loss": train_loss, "test_loss": test_loss, "test": test, "time_eval_s": round(time.time() - t0, 1)}


_NEARDUP_CHARS = 40


def near_dup_key(text: str) -> str:
    """First 40 letters-only lower-case characters (listing variants share it)."""
    return re.sub("[^a-z]+", " ", text.lower()).strip()[:_NEARDUP_CHARS]


def selection_summary(new_items: Sequence[Dict[str, Any]], labelled_keys: set) -> Dict[str, Any]:
    """Sub-category counts of a pick and its near-duplicate rate (key already labelled or earlier in the pick)."""
    by: Dict[str, int] = {}
    by_l2: Dict[str, int] = {}
    dup = 0
    seen = set(labelled_keys)
    for r in new_items:
        by[r.get("subcategory") or "uncategorised"] = by.get(r.get("subcategory") or "uncategorised", 0) + 1
        by_l2[subcat_l2(r)] = by_l2.get(subcat_l2(r), 0) + 1
        key = near_dup_key(r["text"])
        dup += key in seen
        seen.add(key)
    return {"n": len(new_items), "by_stratum": dict(sorted(by.items())), "by_stratum_l2": dict(sorted(by_l2.items())),
            "near_dup_rate": round(dup / max(len(new_items), 1), 4)}


# ---------------------------------------------------------------------------
# Base model (shared by the samplers and batch sizes of a seed)
# ---------------------------------------------------------------------------


def _base_dir(cache_dir: Path, cfg: ScaleRunConfig) -> Path:
    return Path(cache_dir) / cfg.backbone / f"seed{cfg.seed}_n{cfg.n_base}"


def get_base_model(cfg: ScaleRunConfig, data: ScaleData, backbone, cache_dir: Path) -> Tuple[Any, Dict[str, Any]]:
    """(nlp, metrics) of the seed's base model: loaded if a finished cache with the same spec exists
    (``ValueError`` if the spec differs), else trained under an exclusive lock and renamed in atomically."""
    out = _base_dir(cache_dir, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(cfg.base_spec(), data=data.fingerprint)
    idx = base_set(data.pool, cfg.n_base, cfg.seed)
    items = [data.pool[i] for i in idx]
    with open(out.parent / f".{out.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            marker = out / BASE_MARKER
            if marker.exists():
                stored = json.loads(marker.read_text(encoding="utf-8"))
                diff = sorted(k for k in spec if stored.get("spec", {}).get(k) != spec[k])
                if diff:
                    raise ValueError(f"cached base model {out} was trained with other settings ({', '.join(diff)}); "
                                     f"use another --cache-dir or delete it")
                return backbone.load(out / "model"), stored["metrics"]
            staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
            try:
                t0 = time.time()
                with tempfile.TemporaryDirectory() as tmp:
                    nlp, info = backbone.train(items, data.dev, Path(tmp), cfg.seed)
                metrics = evaluate_model(nlp, data, items)
                metrics.update(info, base_train_wall_s=round(time.time() - t0, 1))
                backbone.save(nlp, staging / "model")
                (staging / BASE_MARKER).write_text(json.dumps({"spec": spec, "metrics": metrics}))
                if out.exists():
                    shutil.rmtree(out)
                os.replace(staging, out)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return nlp, metrics


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def auc(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Mean of a metric over the label range (trapezoid, normalised by the range)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 2 or xs[-1] == xs[0]:
        return float(ys[-1]) if len(ys) else 0.0
    return float(np.trapezoid(ys, xs) / (xs[-1] - xs[0]))


def gpu_lock_path(cache_dir: Union[str, Path]) -> Path:
    """The pick lock of this job's GPU: one per Slurm job, since jobs on one node have their own GPUs but share the
    node-local cache dir (ada 29534/29535 queued behind each other's picks with a node-wide lock)."""
    job = os.environ.get("SLURM_JOB_ID")
    return Path(cache_dir) / (f".gpu_pick.{job}.lock" if job else ".gpu_pick.lock")


class _GpuLock:
    """Exclusive file lock so that only one worker at a time holds a pool's embeddings on the GPU
    (8 workers x 2.4 GB would not fit an 11 GB card). A no-op when ``path`` is None."""

    def __init__(self, path: Optional[Path]):
        self.path = path
        self.fh = None

    def __enter__(self):
        if self.path is not None:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(self.path, "w")
            fcntl.flock(self.fh, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if self.fh is not None:
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()


def pick(cfg: ScaleRunConfig, nlp, texts: Sequence[str], k: int, round_seed: int,
         device: Optional[str] = None, gpu_lock: Optional[Path] = None) -> Tuple[List[int], Dict[str, float]]:
    """Indices (into ``texts``) of the next batch and the seconds spent embedding / picking.

    Embeddings are computed with the model's own backbone (CPU for spaCy), the k-means++ seeding runs on
    ``device`` (CUDA if available); ``gpu_lock`` serialises the GPU part across worker processes."""
    from ecommerce_ner import badge_fast as bf
    t0 = time.time()
    if cfg.sampler == "random":
        return bf.pick_random(len(texts), k, round_seed), {"embed_s": 0.0, "pick_s": round(time.time() - t0, 2)}
    with _EMBED_SLOTS or contextlib.nullcontext():   # G is alive from here to the pick (see init_worker)
        G, _, _ = bf.batched_gradient_embeddings(nlp, texts, cfg.embed_batch_size, dtype=getattr(np, cfg.dtype))
        t1 = time.time()
        on_gpu = (device or bf.default_device()).startswith("cuda")
        with _GpuLock(gpu_lock if on_gpu else None):
            picks = bf.pick_badge(G, k, round_seed, device=device)
            if on_gpu:
                import torch
                torch.cuda.empty_cache()
        del G
    return picks, {"embed_s": round(t1 - t0, 1), "pick_s": round(time.time() - t1, 1)}


def _atomic_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def run_scale_run(
    cfg: ScaleRunConfig,
    data: ScaleData,
    backbone,
    cache_dir: Path,
    out_path: Path,
    resume: bool = True,
    device: Optional[str] = None,
    checkpoint: Optional[bool] = None,
) -> Dict[str, Any]:
    """Run one (backbone, sampler, seed, batch) cell; see the module docstring.

    The result JSON is rewritten after every round (``complete: false``) and a
    killed run resumes from it: the labelled set is rebuilt from the stored
    picks, and the model needed for the next pick is loaded from the run's
    checkpoint directory (spaCy; ``checkpoint`` defaults to True for spaCy) or
    retrained from the stored labelled set (transformer: 500 MB per run is too
    much disk).
    """
    out_path = Path(out_path)
    checkpoint = (cfg.backbone == "spacy") if checkpoint is None else checkpoint
    ckpt = out_path.with_suffix(".ckpt")
    t_run = time.time()
    cfg_dict = dataclasses.asdict(cfg)

    idx_base = base_set(data.pool, cfg.n_base, cfg.seed)
    pool_ids = [r["parent_asin"] for r in data.pool]
    by_asin = {a: i for i, a in enumerate(pool_ids)}
    labelled_idx: List[int] = list(idx_base)
    state: Dict[str, Any] = {"arm": f"{cfg.sampler}", "config": cfg_dict, "curve": [], "complete": False,
                             "data_fingerprint": data.fingerprint}

    if resume and out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        if old["config"] != cfg_dict or old.get("data_fingerprint") != data.fingerprint:
            raise ValueError(f"{out_path} was produced with another config / data; use another --tag")
        if old.get("complete"):
            return old
        state = old
        for entry in state["curve"][1:]:
            labelled_idx.extend(by_asin[a] for a in entry["selected"]["asins"])

    nlp, base_metrics = get_base_model(cfg, data, backbone, cache_dir)
    if not state["curve"]:
        state["curve"].append({"round": 0, "labels": len(labelled_idx), "time_pick_s": 0.0, "time_train_s":
                               base_metrics.get("train_seconds"), "dev_f": base_metrics.get("dev_f"),
                               "epochs": base_metrics.get("epochs_run"),
                               **{k: base_metrics[k] for k in ("train_loss", "test_loss", "test")}})
        _atomic_write(out_path, state)

    done = len(state["curve"]) - 1
    if done > 0:   # the model after round `done`, needed to pick round done + 1
        if checkpoint and (ckpt / "model").exists():
            nlp = backbone.load(ckpt / "model")
        else:
            logger.info("resume: retraining the round-%d model from the stored labelled set", done)
            with tempfile.TemporaryDirectory() as tmp:
                nlp, _ = backbone.train([data.pool[i] for i in labelled_idx], data.dev, Path(tmp),
                                        cfg.seed * 1000 + done)

    for rnd in range(done + 1, cfg.n_rounds + 1):
        labelled_set = set(labelled_idx)
        unl = np.asarray([i for i in range(len(data.pool)) if i not in labelled_set])
        if len(unl) == 0:
            break
        k = min(cfg.batch, len(unl))
        round_seed = cfg.seed * 1000 + rnd
        picks, tp = pick(cfg, nlp, [data.pool[int(i)]["text"] for i in unl], k, round_seed, device,
                         gpu_lock=gpu_lock_path(cache_dir))
        new_idx = [int(unl[p]) for p in picks]
        assert len(set(new_idx)) == len(new_idx) and not set(new_idx) & labelled_set
        keys = {near_dup_key(data.pool[i]["text"]) for i in labelled_idx}
        sel = selection_summary([data.pool[i] for i in new_idx], keys)
        sel["asins"] = [pool_ids[i] for i in new_idx]
        labelled_idx.extend(new_idx)
        items = [data.pool[i] for i in labelled_idx]

        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            nlp, info = backbone.train(items, data.dev, Path(tmp), round_seed)
        t_train = time.time() - t0
        metrics = evaluate_model(nlp, data, items)
        state["curve"].append({
            "round": rnd, "labels": len(items), "train_loss": metrics["train_loss"], "test_loss": metrics["test_loss"],
            "test": metrics["test"], "dev_f": info.get("dev_f"), "epochs": info.get("epochs_run"),
            "time_train_s": round(t_train, 1), "time_pick_s": round(tp["embed_s"] + tp["pick_s"], 1),
            "time_embed_s": tp["embed_s"], "time_eval_s": metrics["time_eval_s"], "selected": sel})
        if checkpoint:
            shutil.rmtree(ckpt, ignore_errors=True)
            backbone.save(nlp, ckpt / "model")
        _atomic_write(out_path, state)
        logger.info("[%s %s s%d b%d] round %d: labels=%d test_loss=%.4f F1=%.4f (%.0fs train, %.0fs pick)",
                    cfg.backbone, cfg.sampler, cfg.seed, cfg.batch, rnd, len(items), metrics["test_loss"],
                    metrics["test"]["ents_f"], t_train, tp["embed_s"] + tp["pick_s"])

    xs = [c["labels"] for c in state["curve"]]
    state.update(
        complete=True, wall_time_s=round(time.time() - t_run, 1),
        auc_test_loss=round(auc(xs, [c["test_loss"] for c in state["curve"]]), 6),
        auc_train_loss=round(auc(xs, [c["train_loss"] for c in state["curve"]]), 6),
        auc_f=round(auc(xs, [c["test"]["ents_f"] for c in state["curve"]]), 6),
        final_test_loss=state["curve"][-1]["test_loss"], final_f=state["curve"][-1]["test"]["ents_f"],
        final_macro_f=state["curve"][-1]["test"]["macro_f"], labels_spent=xs[-1] - xs[0])
    _atomic_write(out_path, state)
    shutil.rmtree(ckpt, ignore_errors=True)
    return state


# ---------------------------------------------------------------------------
# Timing / projected cost
# ---------------------------------------------------------------------------


def measure_round(cfg: ScaleRunConfig, data: ScaleData, backbone, cache_dir: Path, device: Optional[str] = None
                  ) -> Dict[str, float]:
    """Time one BADGE-style round (embed + pick + train + evaluate) of ``cfg`` plus the base model.

    Used by ``badge_scale.py timing``; the numbers feed ``project_cost``."""
    base_t0 = time.time()
    nlp, bm = get_base_model(cfg, data, backbone, cache_dir)
    base_s = bm.get("base_train_wall_s", time.time() - base_t0)
    idx = base_set(data.pool, cfg.n_base, cfg.seed)
    ls = set(idx)
    unl = [i for i in range(len(data.pool)) if i not in ls]
    k = min(cfg.batch, len(unl))
    picks, tp = pick(dataclasses.replace(cfg, sampler="badge"), nlp,
                     [data.pool[i]["text"] for i in unl], k, cfg.seed * 1000 + 1, device,
                     gpu_lock=gpu_lock_path(cache_dir))
    items = [data.pool[i] for i in idx] + [data.pool[unl[p]] for p in picks]
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        nlp2, info = backbone.train(items, data.dev, Path(tmp), cfg.seed * 1000 + 1)
    train_s = time.time() - t0
    ev = evaluate_model(nlp2, data, items)
    return {"backbone": cfg.backbone, "batch": cfg.batch, "n_base": cfg.n_base, "n_pool": len(unl),
            "n_train": len(items), "base_train_s": round(base_s, 1), "train_s": round(train_s, 1),
            "train_s_per_title": train_s / max(len(items), 1), "embed_s": tp["embed_s"], "pick_s": tp["pick_s"],
            "eval_s": ev["time_eval_s"], "epochs_run": info.get("epochs_run"),
            "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}


def project_cost(
    timings: Sequence[Dict[str, Any]],
    seeds: Dict[str, int],
    batches: Sequence[int] = (10_000, 5_000, 1_000),
    n_base: int = 50_000,
    total: int = 100_000,
    samplers: Sequence[str] = SAMPLERS,
    pool_total: Optional[int] = None,
    week_fraction_limit: float = 1.0,
) -> Dict[str, Any]:
    """Projected cost of the full grid from measured one-round timings.

    ``timings``: ``measure_round`` outputs (one or more per backbone, averaged). Per backbone the
    model is: training ``train_s_per_title`` x labelled titles, evaluation ``eval_s`` (fixed test set
    plus the labelled set, folded into one constant), BADGE embedding ``embed_s_per_title`` x
    unlabelled pool and the k-means++ pick ``pick_s_per_pool_pick`` x unlabelled pool x batch (one
    pass over the pool per pick). A run of batch ``b`` has ``ceil((total - n_base) / b)`` rounds;
    round r trains on ``n_base + r*b`` titles and picks from ``pool_total - n_base - (r-1)*b``. The
    base model is trained once per (backbone, seed). spaCy cost is CPU-hours (training is CPU-bound),
    transformer cost GPU-hours (training and embedding both on the GPU). A cell is flagged
    ``needs_owner_signoff`` when its projected cost exceeds ``week_fraction_limit`` of one week of the
    matching allowance (40 CPUs / 4 GPUs).
    """
    per: Dict[str, Dict[str, float]] = {}
    for backbone in sorted({t["backbone"] for t in timings}):
        ts = [t for t in timings if t["backbone"] == backbone]
        per[backbone] = {
            "train_s_per_title": float(np.mean([t["train_s_per_title"] for t in ts])),
            "eval_s": float(np.mean([t["eval_s"] for t in ts])),
            "base_train_s": float(np.mean([t["base_train_s"] for t in ts])),
            "embed_s_per_title": float(np.mean([t["embed_s"] / max(t["n_pool"], 1) for t in ts])),
            "pick_s_per_pool_pick": float(np.mean([t["pick_s"] / max(t["n_pool"] * min(t["batch"], t["n_pool"]), 1)
                                                   for t in ts])),
            "pool_total": float(pool_total or np.mean([t["n_pool"] + t["n_base"] for t in ts]))}
    cells = []
    totals: Dict[str, float] = {}
    for backbone, p in per.items():
        n_seeds = seeds.get(backbone, 0)
        unit = "cpu_hours" if backbone == "spacy" else "gpu_hours"
        allowance = (CPU_HOURS_PER_WEEK if backbone == "spacy" else GPU_HOURS_PER_WEEK) * week_fraction_limit
        base_h = n_seeds * p["base_train_s"] / 3600
        totals[unit] = totals.get(unit, 0.0) + base_h
        cells.append({"backbone": backbone, "batch": "base", "seeds": n_seeds, unit: round(base_h, 1),
                      "needs_owner_signoff": base_h > allowance})
        for b in batches:
            rounds = max(int(math.ceil((total - n_base) / b)), 1)
            for sampler in samplers:
                run_s = 0.0
                for r in range(1, rounds + 1):
                    run_s += p["train_s_per_title"] * (n_base + r * b) + p["eval_s"]
                    if sampler == "badge":
                        unl = max(p["pool_total"] - n_base - (r - 1) * b, 0)
                        run_s += p["embed_s_per_title"] * unl + p["pick_s_per_pool_pick"] * unl * min(b, unl)
                hours = n_seeds * run_s / 3600
                totals[unit] = totals.get(unit, 0.0) + hours
                cells.append({"backbone": backbone, "batch": b, "sampler": sampler, "rounds": rounds,
                              "seeds": n_seeds, "per_run_hours": round(run_s / 3600, 2), unit: round(hours, 1),
                              "needs_owner_signoff": hours > allowance})
    return {"per_backbone": per, "cells": cells,
            "totals": {k: round(v, 1) for k, v in totals.items()},
            "weeks_at_full_allowance": {"spacy_cpu": round(totals.get("cpu_hours", 0.0) / CPU_HOURS_PER_WEEK, 2),
                                        "transformer_gpu": round(totals.get("gpu_hours", 0.0) / GPU_HOURS_PER_WEEK, 2)}}


# ---------------------------------------------------------------------------
# Random-only learning curve (where does n_base sit?)
# ---------------------------------------------------------------------------


def learning_curve(cfg: ScaleRunConfig, data: ScaleData, backbone, sizes: Sequence[int], out_path: Path,
                   ) -> Dict[str, Any]:
    """Random subsets (nested prefixes of the seed's permutation) of each size, trained from scratch and
    evaluated like a study round. Resumable per size; one JSON."""
    out_path = Path(out_path)
    perm = base_set(data.pool, len(data.pool), cfg.seed)
    res: Dict[str, Any] = {"config": dataclasses.asdict(cfg), "sizes": list(sizes), "points": [],
                           "data_fingerprint": data.fingerprint}
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        if old["config"] != res["config"] or old["data_fingerprint"] != data.fingerprint:
            raise ValueError(f"{out_path} was produced with another config / data")
        res = old
    done = {p["labels"] for p in res["points"]}
    for n in sizes:
        if n in done:
            continue
        items = [data.pool[i] for i in perm[:n]]
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            nlp, info = backbone.train(items, data.dev, Path(tmp), cfg.seed)
        m = evaluate_model(nlp, data, items)
        res["points"].append({"labels": n, "train_loss": m["train_loss"], "test_loss": m["test_loss"],
                              "test": m["test"], "dev_f": info.get("dev_f"), "epochs": info.get("epochs_run"),
                              "time_train_s": round(time.time() - t0, 1)})
        res["points"].sort(key=lambda p: p["labels"])
        _atomic_write(out_path, res)
        logger.info("learning curve n=%d: test_loss=%.4f F1=%.4f", n, m["test_loss"], m["test"]["ents_f"])
    return res


# ---------------------------------------------------------------------------
# Process-pool workers of experiments/badge_scale.py (here, not in the script, so that SPAWNED workers can unpickle
# them by module reference; see badge_scale.worker_context for why the workers cannot be forked)
# ---------------------------------------------------------------------------

_WORKER_DATA: Optional[ScaleData] = None
#: a semaphore shared by the workers (``--embed-slots``), or None: at most that many hold a BADGE matrix at once
_EMBED_SLOTS = None


def load_scale_data(data_dir: Union[str, Path], pool_limit: int = 0) -> ScaleData:
    data = ScaleData.load(Path(data_dir))
    if pool_limit:   # smoke tests only: the pool is already in random order
        data = ScaleData(data.pool[:pool_limit], data.dev, data.test)
    return data


def init_worker(data_dir: str, pool_limit: int, embed_slots=None) -> None:
    """Per-worker data and the shared embed-slot semaphore. Measured peak per spaCy worker (local, one late round:
    100k labelled, 385k pool): 2.9 GB while training, 4.8 GB while holding the float32 BADGE matrix (2.0 GB); eight
    workers all at that peak do not fit a 30 GB job, eight training plus two embedding do."""
    global _WORKER_DATA, _EMBED_SLOTS
    _EMBED_SLOTS = embed_slots
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("ecommerce_ner.scale_study").setLevel(logging.INFO)
    _WORKER_DATA = load_scale_data(data_dir, pool_limit)


def base_job(cfg_dict: Dict[str, Any], cache_dir: str, gpu_id: Optional[int]) -> int:
    cfg = ScaleRunConfig(**cfg_dict)
    bb = make_backbone(cfg, gpu_id)
    bb.setup()
    get_base_model(cfg, _WORKER_DATA, bb, Path(cache_dir))
    return cfg.seed


def run_job(cfg_dict: Dict[str, Any], path: str, cache_dir: str, gpu_id: Optional[int], device: Optional[str]):
    cfg = ScaleRunConfig(**cfg_dict)
    bb = make_backbone(cfg, gpu_id)
    bb.setup()
    res = run_scale_run(cfg, _WORKER_DATA, bb, Path(cache_dir), Path(path), device=device)
    return cfg.sampler, cfg.seed, cfg.batch, res["final_test_loss"], res["final_f"], res["wall_time_s"]
