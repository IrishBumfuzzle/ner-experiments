"""Training-set curation for the closed loop (Phase 5, stage 5).

:func:`curate_training_set` merges human-verified annotations, optional extra
sources (e.g. Judge-corrected or LLM-gold items) and validated synthetic items
into one training list:

- drops Studio ``skipped`` items and invalid spans (unknown label, out of
  bounds, empty; edge whitespace is trimmed; overlaps keep the longer span).
  A synthetic item with any invalid span is dropped entirely;
- removes anything whose normalised text is in the evaluation set (and
  synthetic near-duplicates of evaluation titles) -- evaluation leakage guard;
- dedupes across sources by normalised text (and ASIN): human wins over extra,
  extra over synthetic; the latest human annotation of a title wins; synthetic
  near-duplicates (char-3-gram Jaccard) of kept items are dropped;
- caps the synthetic share of the final set (``max_synthetic_share=0`` is the
  no-synthetic ablation), preferring Judge-verified synthetic items;
- keeps provenance: every item gets ``origin`` (the bucket it came from);
  existing ``source`` / ``provenance`` fields are preserved.

:func:`assert_no_synthetic` guards evaluation sets (synthetic data never enters
evaluation).
"""

import copy
import logging
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ecommerce_ner.llm_guidelines import LABELS, Span, to_span_tuples
from ecommerce_ner.synthetic import NearDuplicateIndex, normalize_text

logger = logging.getLogger(__name__)


def is_synthetic(item: Mapping[str, Any]) -> bool:
    prov = item.get("provenance") if isinstance(item.get("provenance"), Mapping) else {}
    return (item.get("source") == "synthetic" or item.get("origin") == "synthetic"
            or item.get("action") == "synthetic" or str(item.get("parent_asin", "")).startswith("SYN-")
            or str(prov.get("generator", "")).startswith("synthetic"))


def assert_no_synthetic(items: Iterable[Mapping[str, Any]], name: str = "evaluation set") -> None:
    """Raise ValueError if any item is synthetic (leakage guard for dev/test sets)."""
    bad = [it.get("parent_asin") or it.get("text", "")[:40] for it in items if is_synthetic(it)]
    if bad:
        raise ValueError(f"{len(bad)} synthetic item(s) in {name}: {bad[:5]}")


def clean_spans(text: str, entities: Any, labels: Sequence[str] = LABELS) -> Tuple[List[Span], Counter]:
    """Validate spans; returns (clean sorted non-overlapping spans, Counter of drop reasons)."""
    dropped: Counter = Counter()
    valid: List[Span] = []
    try:
        spans = to_span_tuples(entities)
    except (TypeError, ValueError, IndexError, KeyError):
        dropped["malformed"] += 1
        return [], dropped
    for s, e, lab in spans:
        if lab not in labels:
            dropped["bad_label"] += 1
            continue
        if not (0 <= s < e <= len(text)):
            dropped["out_of_bounds"] += 1
            continue
        seg = text[s:e]
        if not seg.strip():
            dropped["empty"] += 1
            continue
        s += len(seg) - len(seg.lstrip())
        e -= len(seg) - len(seg.rstrip())
        valid.append((s, e, lab))
    kept: List[Span] = []
    for sp in sorted(set(valid), key=lambda x: (-(x[1] - x[0]), x[0])):
        if any(sp[0] < o[1] and o[0] < sp[1] for o in kept):
            dropped["overlap"] += 1
            continue
        kept.append(sp)
    dropped["duplicate_span"] += len(valid) - len(set(valid))
    if not dropped["duplicate_span"]:
        del dropped["duplicate_span"]
    return sorted(kept), dropped


@dataclass
class CurationResult:
    items: List[Dict[str, Any]] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)


def curate_training_set(
    human: Sequence[Mapping[str, Any]],
    synthetic: Sequence[Mapping[str, Any]] = (),
    max_synthetic_share: Optional[float] = 0.3,
    *,
    extra: Sequence[Mapping[str, Any]] = (),
    extra_origin: str = "extra",
    eval_texts: Iterable[str] = (),
    near_dup_threshold: Optional[float] = 0.9,
    labels: Sequence[str] = LABELS,
    drop_skipped: bool = True,
    prefer_judge_verified: bool = True,
    seed: int = 42,
) -> CurationResult:
    """Merge + clean + dedupe + cap. See module docstring.

    Args:
        human: human-verified annotations (Studio schema); highest priority.
        synthetic: synthetic items (from :class:`~ecommerce_ner.synthetic.SyntheticGenerator`).
        max_synthetic_share: max fraction of the FINAL set that is synthetic
            (0 = none, None or >= 1 = uncapped).
        extra: other non-synthetic items (e.g. Judge-corrected NER output, LLM gold),
            priority between human and synthetic; tagged ``origin=extra_origin``.
        eval_texts: dev/test titles that must not appear in training.
        near_dup_threshold: Jaccard threshold for synthetic near-duplicates (None = exact only).
    """
    if extra_origin in ("human", "synthetic"):
        raise ValueError("extra_origin must differ from 'human' and 'synthetic'")
    rng = random.Random(seed)
    buckets = [("human", list(human)), (extra_origin, list(extra)), ("synthetic", list(synthetic))]
    stats: Dict[str, Any] = {"input": {b: len(items) for b, items in buckets},
                             "dropped": {b: Counter() for b, _ in buckets}, "spans_dropped": Counter()}
    eval_index = NearDuplicateIndex(eval_texts)
    seen_text: Dict[str, str] = {}
    seen_asin: set = set()
    kept_index = NearDuplicateIndex()
    kept: Dict[str, List[Dict[str, Any]]] = {b: [] for b, _ in buckets}

    for bucket, items in buckets:
        synth_bucket = bucket == "synthetic"
        if bucket == "human":  # latest annotation of a title wins
            items = sorted(items, key=lambda it: -float(it.get("timestamp") or 0.0))
        elif synth_bucket and prefer_judge_verified:  # Judge-verified items win near-dup ties
            items = sorted(items, key=lambda it: not bool((it.get("provenance") or {}).get("judge_verified")))
        drops = stats["dropped"][bucket]
        for raw in items:
            text = raw.get("text")
            if not isinstance(text, str) or not text.strip():
                drops["empty_text"] += 1
                continue
            if drop_skipped and raw.get("action") == "skipped":
                drops["skipped"] += 1
                continue
            if not synth_bucket and is_synthetic(raw):
                drops["synthetic_in_non_synthetic_source"] += 1
                continue
            spans, span_drops = clean_spans(text, raw.get("entities"), labels)
            if span_drops:
                stats["spans_dropped"].update(span_drops)
                if synth_bucket:
                    drops["invalid_spans"] += 1
                    continue
            key = normalize_text(text)
            if eval_index.contains_exact(text):
                drops["in_eval_set"] += 1
                continue
            if synth_bucket and near_dup_threshold is not None and len(eval_index):
                if eval_index.max_similarity(text)[0] >= near_dup_threshold:
                    drops["near_dup_of_eval"] += 1
                    continue
            if key in seen_text:
                drops[f"duplicate_of_{seen_text[key]}"] += 1
                continue
            asin = raw.get("parent_asin")
            if asin and not synth_bucket and asin in seen_asin:
                drops["duplicate_asin"] += 1
                continue
            if synth_bucket and near_dup_threshold is not None and len(kept_index):
                if kept_index.max_similarity(text)[0] >= near_dup_threshold:
                    drops["near_duplicate"] += 1
                    continue
            item = copy.deepcopy(dict(raw))
            item["entities"] = [[s, e, lab] for s, e, lab in spans]
            item["origin"] = bucket
            if synth_bucket:
                item["source"] = "synthetic"
            seen_text[key] = bucket
            if asin:
                seen_asin.add(asin)
            kept_index.add([text])
            kept[bucket].append(item)

    n_real = len(kept["human"]) + len(kept[extra_origin])
    synth = kept["synthetic"]
    rng.shuffle(synth)
    if prefer_judge_verified:
        synth.sort(key=lambda it: not bool((it.get("provenance") or {}).get("judge_verified")))
    if max_synthetic_share is None or max_synthetic_share >= 1:
        cap = len(synth)
    elif max_synthetic_share <= 0:
        cap = 0
    else:
        cap = int(math.floor(max_synthetic_share * n_real / (1.0 - max_synthetic_share) + 1e-9))
    if len(synth) > cap:
        stats["dropped"]["synthetic"]["over_share_cap"] += len(synth) - cap
        synth = synth[:cap]

    items = kept["human"] + kept[extra_origin] + synth
    total = len(items)
    stats["kept"] = {"human": len(kept["human"]), extra_origin: len(kept[extra_origin]), "synthetic": len(synth)}
    stats["total"] = total
    stats["synthetic_share"] = round(len(synth) / total, 4) if total else 0.0
    stats["max_synthetic_share"] = max_synthetic_share
    stats["synthetic_cap"] = cap
    stats["label_counts"] = {b: dict(Counter(e[2] for it in (kept[b] if b != "synthetic" else synth)
                                             for e in it["entities"])) for b, _ in buckets}
    stats["dropped"] = {b: dict(c) for b, c in stats["dropped"].items()}
    stats["spans_dropped"] = dict(stats["spans_dropped"])
    return CurationResult(items=items, stats=stats)


__all__ = ["curate_training_set", "CurationResult", "clean_spans", "is_synthetic", "assert_no_synthetic"]
