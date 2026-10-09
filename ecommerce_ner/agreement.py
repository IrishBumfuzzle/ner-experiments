"""Inter-annotator agreement for the gold set (Phase 1 exit gate).

The plan asks for agreement measured on 100 double-labelled items before the
gold set is trusted. ``export_double_label_sample`` writes such a sample as
a Studio queue *without* pre-annotations (so the second annotator labels
independently), and ``span_agreement`` compares two annotation sets matched
by ``parent_asin``:

    span_f1       exact (start, end, label) span F1, one set as reference
                  (symmetric: F1 does not depend on which is the reference)
    per_label     span F1 per label
    exact_doc     share of documents whose span sets are identical
    token_kappa   Cohen's kappa over per-token labels (entity label or O)
                  on whitespace-free character-offset tokens
"""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ecommerce_ner.strata import neyman_allocation

Span = Tuple[int, int, str]


def _spans(item: Dict[str, Any]) -> set:
    out = set()
    for e in item.get("entities", []):
        if isinstance(e, dict):
            out.add((int(e.get("start", e.get("start_char"))), int(e.get("end", e.get("end_char"))), str(e["label"])))
        else:
            out.add((int(e[0]), int(e[1]), str(e[2])))
    return out


def _token_labels(text: str, spans: set) -> List[str]:
    """Label per whitespace-delimited token: the label of the span covering its
    first character, else "O"."""
    labels = []
    i = 0
    for tok in text.split():
        start = text.index(tok, i)
        i = start + len(tok)
        lab = "O"
        for s, e, l in spans:
            if s <= start < e:
                lab = l
                break
        labels.append(lab)
    return labels


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    if not a:
        return float("nan")
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def span_agreement(a_items: Sequence[Dict[str, Any]], b_items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Agreement between two annotation sets (matched by parent_asin, else text)."""
    key = lambda it: it.get("parent_asin") or it["text"]
    b_by = {key(it): it for it in b_items}
    tp = fp = fn = 0
    per = Counter()
    exact = 0
    tok_a: List[str] = []
    tok_b: List[str] = []
    n = 0
    mismatched_text = 0
    for it in a_items:
        other = b_by.get(key(it))
        if other is None:
            continue
        if other["text"] != it["text"]:
            mismatched_text += 1
            continue
        n += 1
        sa, sb = _spans(it), _spans(other)
        tp += len(sa & sb); fp += len(sb - sa); fn += len(sa - sb)
        for s in sa & sb:
            per[(s[2], "tp")] += 1
        for s in sb - sa:
            per[(s[2], "fp")] += 1
        for s in sa - sb:
            per[(s[2], "fn")] += 1
        exact += sa == sb
        tok_a += _token_labels(it["text"], sa)
        tok_b += _token_labels(it["text"], sb)
    f1 = lambda t, p, m: (2 * t / (2 * t + p + m)) if (2 * t + p + m) else 1.0
    labels = sorted({lab for lab, _ in per})
    return {
        "n_docs": n,
        "n_text_mismatch": mismatched_text,
        "span_f1": round(f1(tp, fp, fn), 4),
        "per_label": {lab: round(f1(per[(lab, "tp")], per[(lab, "fp")], per[(lab, "fn")]), 4) for lab in labels},
        "exact_doc": round(exact / n, 4) if n else None,
        "token_kappa": round(cohen_kappa(tok_a, tok_b), 4) if tok_a else None,
        "n_tokens": len(tok_a),
    }


def export_double_label_sample(
    gold_items: Sequence[Dict[str, Any]],
    output_path: Union[str, Path],
    n: int = 100,
    seed: int = 42,
    stratify_by_category: bool = True,
) -> Path:
    """Write ``n`` gold items as a Studio queue with no pre-annotations.

    Stratified by category (proportional, at least one per category while
    the budget allows) so agreement is measured across the catalogue. Quotas
    use largest-remainder rounding capped at each category's size, so exactly
    ``min(n, len(gold_items))`` items are written.
    """
    rng = np.random.default_rng(seed)
    items = list(gold_items)
    if stratify_by_category:
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for it in items:
            groups.setdefault(it.get("category") or "Other", []).append(it)
        # Equal spreads turn Neyman allocation into proportional allocation.
        quota = neyman_allocation({h: len(v) for h, v in groups.items()}, {h: 1.0 for h in groups}, n)
        chosen = []
        for h, v in groups.items():
            idx = rng.permutation(len(v))[: quota[h]]
            chosen += [v[int(i)] for i in idx]
    else:
        chosen = [items[int(i)] for i in rng.permutation(len(items))[:n]]
    queue = [{"parent_asin": it["parent_asin"], "text": it["text"], "brand_hint": it.get("brand_hint", ""),
              "category": it.get("category", ""), "uncertainty_score": 0.5, "diversity_score": 0.5,
              "combined_priority": 0.5, "model_predictions": [], "purpose": "double_label_agreement"}
             for it in chosen[:n]]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(queue, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
