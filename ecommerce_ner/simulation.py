"""Simulated-annotator harness for comparing AL samplers (study Level 2).

A gold-labelled pool plays the human (``GoldOracle``), so many seeds are
affordable. Every arm of one seed shares the same seed set, start model,
per-round budget, number of rounds, retraining recipe and evaluation sets:

    pool   gold_train (LLM gold, 6.2k titles) minus the seed set
    dev    gold_dev -- early stopping / best checkpoint / optional swap gate
    test   gold_test -- reported only; never sampled, never used to choose
    test_strat  gold_test_strat (optional, when the file exists) -- the
           category-stratified, gold-disjoint test set; reported only, under
           ``"test_strat"`` next to ``"test"``, for the across-category metrics

Per round: score the unlabelled pool once (``uncertainty.score_texts``), let
the sampler pick B items, reveal their gold labels, fine-tune the current
model on them plus replay drawn from everything labelled before (the replay
mix -- ``replay_ratio`` = old share of the mix, 0.8 = 20/80 new/old -- is a
study variable), then evaluate. The oracle only answers for items the
sampler asked about; the LTR sampler additionally sees only its top-k
relevances per slate.

``run_simulation`` returns (and writes) a JSON learning curve: one entry per
round with labels spent, detailed gold-test metrics (``evaluation.py``), dev
F1, and what was selected.
"""

import dataclasses
import fcntl
import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import ProductRecord
from ecommerce_ner.evaluation import STRAT_SPLIT, evaluate_detailed, gold_dir, gold_split_exists, load_gold_split
from ecommerce_ner.model import EcommerceNERModel
from ecommerce_ner.record_cache import load_record_cache, record_cache_exists
from ecommerce_ner.strata import OTHER, build_strata, demand_score, stratum_of

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Oracle
# ---------------------------------------------------------------------------


class GoldOracle:
    """Simulated annotator backed by gold labels.

    ``label(candidates)`` returns Studio-schema annotations for exactly the
    requested items (``action`` = approved if the model's pre-annotation was
    already right, else corrected) and counts the labels spent.

    Corrections are counted against gold snapped to ``nlp``'s tokens
    (``gold_spans_for``, the same spans the trainer and evaluator use), so an
    item is not charged for gold boundaries no token-level model can produce.
    The returned ``entities`` stay the raw gold.
    """

    def __init__(self, gold_items: Sequence[Dict[str, Any]], nlp=None):
        self.gold = {g["parent_asin"]: g for g in gold_items}
        self.labels_spent = 0
        self.asked: List[str] = []
        self._nlp = nlp

    @property
    def nlp(self):
        if self._nlp is None:
            import spacy
            self._nlp = spacy.blank("en")  # same tokenizer rules as en_core_web_sm
        return self._nlp

    def __contains__(self, asin: str) -> bool:
        return asin in self.gold

    def label(self, candidates) -> List[Dict[str, Any]]:
        from ecommerce_ner.al_strategies import count_corrections
        from ecommerce_ner.calibration import gold_spans_for
        out = []
        for c in candidates:
            g = self.gold[c.parent_asin]
            gold_snapped = [list(sp) for sp in gold_spans_for(self.nlp, g["text"], g["entities"])]
            n_corr = count_corrections(c.model_predictions or [], gold_snapped)
            out.append({
                "parent_asin": g["parent_asin"], "text": g["text"], "brand_hint": g.get("brand_hint", ""),
                "category": g.get("category", ""), "entities": [list(e) for e in g["entities"]],
                "action": "approved" if n_corr == 0 else "corrected", "corrections": n_corr,
            })
            self.asked.append(c.parent_asin)
        self.labels_spent += len(out)
        return out


# ---------------------------------------------------------------------------
# Config / data
# ---------------------------------------------------------------------------


@dataclass
class SimulationConfig:
    """One (strategy, seed) run. Defaults are the Level-2 protocol."""
    strategy: str = "random"
    seed: int = 0
    n_seed: int = 100               # initial labelled set (random, shared by all arms of a seed)
    budget: int = 50                # labels per round (B)
    n_rounds: int = 10
    replay_ratio: float = 0.8       # old share of each retraining mix (0.8 = 20/80 new/old; the
                                    # Level-2 replay sweep's winner -- 0.25 = 75/25 was the old default)
    retrain_epochs: int = 8
    retrain_learn_rate: float = 0.0005
    start_epochs: int = 15
    start_learn_rate: float = 0.001
    recipe: str = "incremental"     # incremental (fine-tune + replay) | scratch (retrain on all labels)
    swap_gate: bool = False         # keep the old model when dev F1 drops
    pool_subsample: Optional[int] = None  # score a random subset of the pool each round
    beam_width: int = 4
    text_field: str = "title"
    base_model: str = "en_core_web_sm"
    strategy_kwargs: Dict[str, Any] = field(default_factory=dict)
    label: Optional[str] = None     # arm name in results (default: strategy)

    @property
    def arm(self) -> str:
        return self.label or self.strategy


@dataclass
class GoldData:
    pool: List[Dict[str, Any]]
    dev: List[Dict[str, Any]]
    test: List[Dict[str, Any]]
    records: Dict[str, ProductRecord]
    test_strat: Optional[List[Dict[str, Any]]] = None   # gold_test_strat.json, if it exists

    @classmethod
    def load(cls, directory: Optional[Path] = None, record_cache: Optional[Path] = None) -> "GoldData":
        directory = Path(directory or gold_dir())
        cache = Path(record_cache or directory / "gold_records")
        if not record_cache_exists(cache):
            raise FileNotFoundError(
                f"Record cache {cache} missing -- build it with `ecommerce-ner cache-records --gold`.")
        test_strat = load_gold_split(STRAT_SPLIT, directory) if gold_split_exists(STRAT_SPLIT, directory) else None
        return cls(load_gold_split("train", directory), load_gold_split("dev", directory),
                   load_gold_split("test", directory), load_record_cache(cache), test_strat=test_strat)

    def record(self, item: Dict[str, Any]) -> ProductRecord:
        rec = self.records.get(item["parent_asin"])
        if rec is None:
            rec = ProductRecord(parent_asin=item["parent_asin"], title=item["text"],
                                brand=item.get("brand_hint", ""), main_category=item.get("category", ""))
        if rec.title != item["text"]:  # gold text is authoritative
            rec = dataclasses.replace(rec, title=item["text"])
        return rec

    def demand(self) -> Dict[str, float]:
        """Demand weight per ASIN. Strat-test items are not in the record cache
        (only evaluated, never sampled); they carry their own ``rating_number``."""
        out = {a: demand_score(r.rating_number, r.main_category) for a, r in self.records.items()}
        for g in self.test_strat or []:
            if g["parent_asin"] not in out and "rating_number" in g:
                out[g["parent_asin"]] = demand_score(g.get("rating_number"), g.get("category"))
        return out


def seed_set(pool: Sequence[Dict[str, Any]], n_seed: int, seed: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    return [pool[int(i)] for i in rng.permutation(len(pool))[:n_seed]]


def _config(workdir: Path, seed: int) -> PipelineConfig:
    return PipelineConfig(output_dir=workdir / "data", models_dir=workdir / "models",
                          latest_model_dir=workdir / "models" / "latest", random_seed=seed)


#: Completion marker of a start-model cache directory (written last, inside the
#: temp dir before the atomic rename); also records the training settings.
START_MODEL_MARKER = "start_model.json"


def _start_model_spec(items, seed, epochs, learn_rate, base_model) -> Dict[str, Any]:
    return {"seed": int(seed), "epochs": int(epochs), "learn_rate": float(learn_rate),
            "base_model": str(base_model), "n_items": len(items),
            "asins": sorted(str(g.get("parent_asin", "")) for g in items)}


def _check_start_model(out_dir: Path, spec: Dict[str, Any]) -> bool:
    """True if ``out_dir`` holds a finished start model trained with ``spec``.

    Finished = has the completion marker (raises if its settings differ: the
    cache key is only (seed, n_seed), and silently reusing a model trained
    with other epochs / lr / base model / seed set would break the paired
    design), or -- legacy caches written before the marker existed -- has
    ``ner_metadata.json`` and no marker.
    """
    marker = out_dir / START_MODEL_MARKER
    if marker.exists():
        stored = json.loads(marker.read_text(encoding="utf-8"))
        diff = sorted(k for k in spec if k in stored and stored[k] != spec[k])
        if diff:
            raise ValueError(f"Cached start model {out_dir} was trained with other settings ({', '.join(diff)}); "
                             f"use another --cache-dir or delete it")
        return True
    if (out_dir / "ner_metadata.json").exists():
        logger.info(f"{out_dir}: legacy start-model cache (no {START_MODEL_MARKER}); reusing it as finished")
        return True
    return False


def train_start_model(items: Sequence[Dict[str, Any]], dev: Sequence[Dict[str, Any]], out_dir: Path,
                      seed: int, epochs: int = 15, learn_rate: float = 0.001,
                      base_model: str = "en_core_web_sm") -> EcommerceNERModel:
    """Train (or load, if a finished cache exists) the shared start model of a seed.

    Safe under concurrent workers and interrupted runs: an exclusive file lock
    serialises train-or-load per cache directory, training writes into a
    temporary sibling directory, and only a finished model (completion marker
    written last) is atomically renamed to ``out_dir``. A partly trained
    directory is therefore never visible under ``out_dir``.
    """
    from ecommerce_ner.trainer import EcommerceNERTrainer
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    spec = _start_model_spec(items, seed, epochs, learn_rate, base_model)
    with open(out_dir.parent / f".{out_dir.name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if _check_start_model(out_dir, spec):
                return EcommerceNERModel.load(out_dir)
            staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp-", dir=out_dir.parent))
            try:
                model_dir = staging / "model"
                with tempfile.TemporaryDirectory() as tmp:
                    cfg = _config(Path(tmp), seed)
                    cfg.base_spacy_model = base_model
                    EcommerceNERTrainer(cfg).train(list(items), val_data=list(dev), n_epochs=epochs,
                                                   learn_rate=learn_rate, output_dir=model_dir, seed=seed)
                (model_dir / START_MODEL_MARKER).write_text(json.dumps(spec), encoding="utf-8")
                if out_dir.exists():  # an unfinished leftover (no marker, no metadata): replace it
                    shutil.rmtree(out_dir)
                os.replace(model_dir, out_dir)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return EcommerceNERModel.load(out_dir)


def start_model_dir(cache_dir: Path, seed: int, n_seed: int, member: int = 0) -> Path:
    return Path(cache_dir) / (f"start_seed{seed}_n{n_seed}" + ("" if member == 0 else f"_m{member}"))


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def _learning_curve_auc(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Normalised area under F1-vs-labels (mean F1 over the budget range)."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) < 2 or xs[-1] == xs[0]:
        return float(ys[-1]) if len(ys) else 0.0
    return float(np.trapezoid(ys, xs) / (xs[-1] - xs[0]))


def run_simulation(
    cfg: SimulationConfig,
    data: GoldData,
    cache_dir: Path,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run one arm for one seed. See module docstring."""
    from ecommerce_ner.al_strategies import OnlineLTRSampler, sample_candidates
    from ecommerce_ner.trainer import EcommerceNERTrainer
    from ecommerce_ner.uncertainty import score_texts

    t_run = time.time()
    rng = np.random.default_rng(cfg.seed + 7919)
    seeds = seed_set(data.pool, cfg.n_seed, cfg.seed)
    seed_ids = {g["parent_asin"] for g in seeds}
    labelled: List[Dict[str, Any]] = [dict(g, action="approved") for g in seeds]
    unlabelled = [g for g in data.pool if g["parent_asin"] not in seed_ids]
    demand = data.demand()

    model = train_start_model(seeds, data.dev, start_model_dir(cache_dir, cfg.seed, cfg.n_seed), cfg.seed,
                              cfg.start_epochs, cfg.start_learn_rate, cfg.base_model)
    oracle = GoldOracle(data.pool, nlp=model.nlp)
    model_b = None
    if cfg.strategy == "committee":
        model_b = train_start_model(seeds, data.dev, start_model_dir(cache_dir, cfg.seed, cfg.n_seed, 1),
                                    cfg.seed + 10_000, cfg.start_epochs, cfg.start_learn_rate, cfg.base_model)
    ltr = None
    if cfg.strategy == "ltr":
        ltr_kw = {k: v for k, v in cfg.strategy_kwargs.items()
                  if k in ("surrogate", "k", "slate_size", "n_pca", "eta0", "gamma0", "max_relevance",
                           "practical_denominator")}
        ltr = OnlineLTRSampler(model, beam_width=cfg.beam_width, random_state=cfg.seed, **ltr_kw)

    workdir = Path(tempfile.mkdtemp(prefix=f"sim_{cfg.arm}_s{cfg.seed}_"))
    pcfg = _config(workdir, cfg.seed)
    pcfg.base_spacy_model = cfg.base_model
    trainer = EcommerceNERTrainer(pcfg)

    def evaluate(m):
        test = evaluate_detailed(m, data.test, demand=demand)
        strat = evaluate_detailed(m, data.test_strat, demand=demand) if data.test_strat is not None else None
        dev_f = trainer.evaluate(m, list(data.dev))["ents_f"]
        return test, strat, dev_f

    def scores(test, strat):
        return {"test": test, **({"test_strat": strat} if strat is not None else {})}

    test_m, strat_m, dev_f = evaluate(model)
    curve = [{"round": 0, "labels": len(labelled), **scores(test_m, strat_m), "dev_f": dev_f, "swapped": True}]
    observed: Dict[str, List[bool]] = {}
    try:
        for rnd in range(1, cfg.n_rounds + 1):
            if not unlabelled:
                break
            t0 = time.time()
            pool_items = unlabelled
            if cfg.pool_subsample and len(pool_items) > cfg.pool_subsample:
                pool_items = [pool_items[int(i)] for i in rng.permutation(len(pool_items))[: cfg.pool_subsample]]
            records = [data.record(g) for g in pool_items]

            kw = dict(cfg.strategy_kwargs)
            kw.setdefault("random_state", cfg.seed * 1000 + rnd)
            kw.setdefault("text_field", cfg.text_field)
            kw.setdefault("beam_width", cfg.beam_width)  # every beam-based arm (incl. margin) uses cfg's width
            if cfg.strategy in ("uncertainty", "uncertainty-cluster", "neyman", "ltr"):
                feats = score_texts(model, [r.title for r in records], beam_width=cfg.beam_width,
                                    mandatory_weight=kw.get("mandatory_weight", 0.2))
                kw["scores"] = {r.parent_asin: f for r, f in zip(records, feats)}
                kw["beam_width"] = cfg.beam_width
            if cfg.strategy == "coreset":
                embs = [data.record(g).embedding for g in labelled]
                kw["labeled_embeddings"] = np.stack([e for e in embs if e is not None])
            if cfg.strategy == "neyman" and observed:
                kw["observed_error"] = observed_by_stratum(
                    observed, [r.main_category for r in records], kw.get("min_stratum_size", 20))
            if cfg.strategy == "ltr":
                kw["ltr_sampler"] = ltr

            cands = sample_candidates(cfg.strategy, model, records, cfg.budget, model_b=model_b, **kw)
            cands = [c for c in cands if c.parent_asin in oracle][: cfg.budget]
            t_sample = time.time() - t0
            new = oracle.label(cands)

            # Oracle feedback beyond the labels themselves (per raw category; pooled into the
            # sampler's strata at sampling time, see observed_by_stratum).
            for a in new:
                h = stratum_of(data.record(a).main_category)
                observed.setdefault(h, []).append(a["corrections"] > 0)
            if ltr is not None:
                ltr.feedback({a["parent_asin"]: a["corrections"] for a in new})

            chosen = {a["parent_asin"] for a in new}
            unlabelled = [g for g in unlabelled if g["parent_asin"] not in chosen]
            history = list(labelled)
            labelled.extend(new)

            t1 = time.time()
            round_seed = cfg.seed * 1000 + rnd
            replay = None
            if cfg.recipe == "scratch":
                cand, _ = trainer.train(list(labelled), val_data=list(data.dev), n_epochs=cfg.start_epochs,
                                        learn_rate=cfg.start_learn_rate, output_dir=workdir / f"round{rnd}",
                                        seed=round_seed)
            else:
                cand, info = trainer.retrain(new, base_model_path=_save_current(model, workdir, rnd),
                                             historical_data=history, val_data=list(data.dev),
                                             replay_ratio=cfg.replay_ratio, n_epochs=cfg.retrain_epochs,
                                             learn_rate=cfg.retrain_learn_rate, seed=round_seed)
                # Realised old share: replay is capped by the history size, so early rounds can
                # use less than the nominal replay_ratio.
                replay = {"replay_samples": info["replay_samples"], "replay_share": info["replay_share"]}
            t_train = time.time() - t1

            cand_test, cand_strat, cand_dev = evaluate(cand)
            swapped = not cfg.swap_gate or cand_dev >= curve[-1]["dev_f"]
            prev_model = model
            if swapped:
                model, test_m, strat_m, dev_f = cand, cand_test, cand_strat, cand_dev
            if cfg.strategy == "committee":
                model_b = prev_model if swapped else cand
            _cleanup_models(workdir, keep=rnd)

            curve.append({
                "round": rnd, "labels": len(labelled), **scores(test_m, strat_m), "dev_f": dev_f, "swapped": swapped,
                "candidate_test_f": cand_test["ents_f"], "candidate_dev_f": cand_dev,
                "selected": {
                    "n": len(new),
                    "n_categories": len({a["category"] for a in new}),
                    "mean_corrections": round(float(np.mean([a["corrections"] for a in new])), 3) if new else 0.0,
                    "frac_needing_correction": round(float(np.mean([a["corrections"] > 0 for a in new])), 3) if new else 0.0,
                    "asins": sorted(chosen),
                },
                **(replay or {}),
                "time_sample_s": round(t_sample, 2), "time_train_s": round(t_train, 2),
            })
            logger.info(f"[{cfg.arm} s{cfg.seed}] round {rnd}: labels={len(labelled)} "
                        f"test F1={test_m['ents_f']:.4f} dev F1={dev_f:.4f} ({t_sample:.0f}s + {t_train:.0f}s)")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    xs = [c["labels"] for c in curve]
    result = {
        "arm": cfg.arm, "config": dataclasses.asdict(cfg), "curve": curve,
        "final_test_f": curve[-1]["test"]["ents_f"], "final_macro_f": curve[-1]["test"]["macro_f"],
        "final_category_f_std": curve[-1]["test"]["category_f_std"],
        "auc_f": round(_learning_curve_auc(xs, [c["test"]["ents_f"] for c in curve]), 4),
        "auc_macro_f": round(_learning_curve_auc(xs, [c["test"]["macro_f"] for c in curve]), 4),
        "labels_spent": oracle.labels_spent, "wall_time_s": round(time.time() - t_run, 1),
        "ltr_state": ltr.state_dict() if ltr is not None else None,
    }
    if strat_m is not None:
        result.update(strat_summary(curve[-1]["test_strat"]))
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def observed_by_stratum(observed: Dict[str, List[bool]], pool_categories: Sequence[Optional[str]],
                        min_stratum_size: int = 20) -> Dict[str, float]:
    """Observed error rate per sampler stratum.

    ``observed`` holds the oracle's per-item error flags keyed by raw category
    (``stratum_of``). ``NeymanSampler`` pools categories with fewer than
    ``min_stratum_size`` items in the current pool into ``"Other"``, so the
    flags are pooled the same way (a category with no pool items left counts
    as small) before averaging; otherwise errors seen on small categories
    never reach the "Other" stratum they were drawn from.
    """
    raw = [stratum_of(c) for c in pool_categories]
    mapping = dict(zip(raw, build_strata(raw, min_stratum_size)))
    pooled: Dict[str, List[bool]] = {}
    for cat, flags in observed.items():
        pooled.setdefault(mapping.get(cat, OTHER), []).extend(flags)
    return {h: float(np.mean(v)) for h, v in pooled.items() if v}


def strat_summary(strat: Dict[str, Any]) -> Dict[str, Any]:
    """Final-summary keys for the stratified test set (shared with closed_loop)."""
    return {"final_strat_f": strat["ents_f"], "final_strat_macro_f": strat["macro_f"],
            "final_strat_category_f_std": strat["category_f_std"]}


def _save_current(model: EcommerceNERModel, workdir: Path, rnd: int) -> Path:
    path = workdir / f"current_{rnd}"
    model.save(path)
    return path


def _cleanup_models(workdir: Path, keep: int) -> None:
    """Drop checkpoints of earlier rounds (retrain writes a versioned dir per call)."""
    for p in workdir.glob("current_*"):
        if p.name != f"current_{keep}":
            shutil.rmtree(p, ignore_errors=True)
    versions = sorted((workdir / "models").glob("ner_v_*"), key=lambda p: p.stat().st_mtime)
    for p in versions[:-2]:
        shutil.rmtree(p, ignore_errors=True)
