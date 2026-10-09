"""Gold-set loading and detailed NER evaluation.

``evaluate_detailed`` scores a model on gold items (Studio / gold JSON schema)
the same way spaCy's Scorer does -- exact (start_char, end_char, label)
matches against gold spans snapped to the model's tokens -- and adds what the
study needs beyond ``EcommerceNERTrainer.evaluate``:

    micro P/R/F1, macro F1 over labels, per-label P/R/F1,
    per-category micro F1 and its std across categories (the "variance
    across categories" metric), and demand-weighted F1 (each document's
    tp/fp/fn weighted by the demand stand-in, log1p(rating_number)).

Snapped vs raw gold: the primary metrics score against gold snapped to the
model's tokens (``gold_spans_for``: contract, then expand, then
``filter_spans`` -- what a token-level model trained on the same data can
reach). The LLM gold is char-level, and snapping shrinks, expands, merges or
drops some spans (e.g. "iPhone 12" inside "iPhone 12/12 Pro"), so the result
also carries a secondary score against the raw, unsnapped gold char spans
(``raw_ents_p/r/f``) and how many raw gold spans snapping altered
(``gold_snap_altered``, ``gold_snap_altered_frac`` of ``n_gold_spans_raw``).

The category std only counts categories with >= ``min_category_docs`` (10)
documents. gold_test inherits the corpus skew (~80% phone accessories) and
scores ~3 categories, so the study also reports it on ``gold_test_strat``: a
category-stratified, gold-disjoint test set (up to 40 titles from every
category with >= 60 corpus rows; ``scripts/llm_gold/gold_data.py prepare-strat``).
"""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ecommerce_ner.calibration import gold_spans_for, raw_gold_spans
from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.strata import stratum_of

logger = logging.getLogger(__name__)

GOLD_SPLITS = ("train", "dev", "test")
STRAT_SPLIT = "test_strat"   # optional category-stratified test set (gold_test_strat.json)


def gold_dir(config: Optional[PipelineConfig] = None) -> Path:
    return (config or PipelineConfig()).output_dir / "gold"


def load_gold_split(split: str, directory: Union[str, Path, None] = None) -> List[Dict[str, Any]]:
    """``gold_<split>.json`` from ``data_processed/gold`` (or ``directory``)."""
    path = Path(directory or gold_dir()) / f"gold_{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def gold_split_exists(split: str, directory: Union[str, Path, None] = None) -> bool:
    return (Path(directory or gold_dir()) / f"gold_{split}.json").exists()


def gold_path(split: str, suffix: str = ".spacy", config: Optional[PipelineConfig] = None) -> Path:
    return gold_dir(config) / f"gold_{split}{suffix}"


def _prf(tp: float, fp: float, fn: float) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"p": round(p, 4), "r": round(r, 4), "f": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def predict_spans(model, texts: Sequence[str], batch_size: int = 256) -> List[set]:
    nlp = model.nlp
    with nlp.select_pipes(enable=["ner"]):
        return [{(e.start_char, e.end_char, e.label_) for e in doc.ents}
                for doc in nlp.pipe(list(texts), batch_size=batch_size)]


def evaluate_detailed(
    model,
    items: Sequence[Dict[str, Any]],
    labels: Optional[Sequence[str]] = None,
    min_category_docs: int = 10,
    demand: Optional[Mapping[str, float]] = None,
    per_doc: bool = False,
) -> Dict[str, Any]:
    """Detailed entity-level metrics on gold items. See module docstring.

    ``demand`` maps parent_asin -> weight (default: every document weight 1,
    so demand-weighted F1 equals micro F1). ``per_doc`` adds a ``per_doc`` list
    of {parent_asin, category, tp, fp, fn} (input to ``bootstrap_category_f``).
    """
    labels = list(labels or (model.config.taxonomy.all_labels if model.config else PipelineConfig().taxonomy.all_labels))
    preds = predict_spans(model, [g["text"] for g in items])
    tp, fp, fn = defaultdict(float), defaultdict(float), defaultdict(float)
    cat = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    wt = [0.0, 0.0, 0.0]
    raw_c = [0, 0, 0]          # tp / fp / fn against the raw (unsnapped) gold char spans
    n_raw = n_altered = 0
    docs: List[Dict[str, Any]] = []
    for g, pred in zip(items, preds):
        gold = gold_spans_for(model.nlp, g["text"], g.get("entities", []))
        raw = raw_gold_spans(g.get("entities", []))
        raw_c[0] += len(pred & raw); raw_c[1] += len(pred - raw); raw_c[2] += len(raw - pred)
        n_raw += len(raw)
        n_altered += len(raw - gold)
        t, p_, n_ = pred & gold, pred - gold, gold - pred
        for s in t:
            tp[s[2]] += 1
        for s in p_:
            fp[s[2]] += 1
        for s in n_:
            fn[s[2]] += 1
        c = cat[stratum_of(g.get("category"))]
        c[0] += len(t); c[1] += len(p_); c[2] += len(n_); c[3] += 1
        w = float(demand.get(g.get("parent_asin"), 0.0)) if demand is not None else 1.0
        wt[0] += w * len(t); wt[1] += w * len(p_); wt[2] += w * len(n_)
        if per_doc:
            docs.append({"parent_asin": g.get("parent_asin"), "category": stratum_of(g.get("category")),
                         "tp": len(t), "fp": len(p_), "fn": len(n_)})

    micro = _prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    per_label = {lab: {**_prf(tp[lab], fp[lab], fn[lab]), "support": int(tp[lab] + fn[lab])} for lab in labels}
    present = [lab for lab in labels if per_label[lab]["support"] > 0]
    per_cat = {h: {**_prf(v[0], v[1], v[2]), "n_docs": v[3]} for h, v in sorted(cat.items())}
    big = [v["f"] for v in per_cat.values() if v["n_docs"] >= min_category_docs]
    out = {
        "ents_p": micro["p"], "ents_r": micro["r"], "ents_f": micro["f"],
        "macro_f": round(float(np.mean([per_label[lab]["f"] for lab in present])), 4) if present else 0.0,
        "per_label": per_label,
        "per_category": per_cat,
        "category_f_std": round(float(np.std(big)), 4) if len(big) > 1 else 0.0,
        "category_f_min": round(float(min(big)), 4) if big else 0.0,
        "n_categories_scored": len(big),
        "demand_weighted_f": _prf(*wt)["f"],
        "n_docs": len(items),
    }
    raw_m = _prf(*raw_c)
    out.update({
        "raw_ents_p": raw_m["p"], "raw_ents_r": raw_m["r"], "raw_ents_f": raw_m["f"],
        "n_gold_spans_raw": n_raw,
        "gold_snap_altered": n_altered,
        "gold_snap_altered_frac": round(n_altered / n_raw, 4) if n_raw else 0.0,
    })
    if per_doc:
        out["per_doc"] = docs
    return out


def bootstrap_category_f(
    per_doc: Sequence[Mapping[str, Any]],
    n_boot: int = 1000,
    seed: int = 0,
    min_category_docs: int = 10,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Document-level bootstrap CIs for micro F1, per-category F1 and the
    category F1 std (the ``per_doc`` output of ``evaluate_detailed``).

    Resampling is stratified by category (documents are redrawn with
    replacement inside their own category), matching a test set sampled at a
    fixed size per category. Only categories with >= ``min_category_docs``
    documents enter the std, as in ``evaluate_detailed``. Returns
    percentile intervals {"lo", "hi"} at level 1 - ``alpha``.
    """
    by_cat: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
    for d in per_doc:
        by_cat[d["category"]].append((d["tp"], d["fp"], d["fn"]))
    cats = sorted(by_cat)
    arrs = {c: np.asarray(by_cat[c], dtype=float) for c in cats}
    big = [c for c in cats if len(arrs[c]) >= min_category_docs]
    rng = np.random.default_rng(seed)

    def f1(tp, fp, fn):
        return 2 * tp / (2 * tp + fp + fn) if tp else 0.0

    cat_f = {c: np.empty(n_boot) for c in cats}
    micro = np.empty(n_boot)
    std = np.empty(n_boot)
    for b in range(n_boot):
        tot = np.zeros(3)
        for c in cats:
            a = arrs[c]
            s = a[rng.integers(0, len(a), len(a))].sum(axis=0)
            tot += s
            cat_f[c][b] = f1(*s)
        micro[b] = f1(*tot)
        std[b] = np.std([cat_f[c][b] for c in big]) if len(big) > 1 else 0.0

    def ci(x):
        lo, hi = np.quantile(x, [alpha / 2, 1 - alpha / 2])
        return {"lo": round(float(lo), 4), "hi": round(float(hi), 4)}

    return {
        "n_boot": n_boot, "seed": seed, "level": 1 - alpha, "stratified_by": "category",
        "ents_f": ci(micro),
        "category_f_std": ci(std),
        "per_category": {c: {**ci(cat_f[c]), "n_docs": len(arrs[c])} for c in cats},
    }
