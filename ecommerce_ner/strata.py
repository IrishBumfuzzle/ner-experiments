"""Category strata, Neyman budget allocation and the demand stand-in.

Low-variance budget sampling (research plan, stage 4): split a round's budget
B across product categories h with Neyman allocation

    n_h = B * N_h S_h / sum_g N_g S_g,   n_h >= 1,

where N_h is the stratum's pool size and S_h the spread of model error in it.
For a fixed budget this minimises the variance of the estimated overall
error rate. S_h is estimated from the per-item doubt d_i (a proxy for the
probability the model gets the item wrong): the error indicator of stratum h
then has standard deviation sqrt(p_h (1 - p_h)) with p_h = mean_i d_i
(``spread="bernoulli"``), or observed error rates from labels already
collected can be passed in.

Demand stand-in (stage 1): ``products.csv`` has no search volume, so demand
is ``log1p(rating_number) * category_weight``.
"""

import logging
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

OTHER = "Other"


def stratum_of(category: Optional[str]) -> str:
    return (category or "").strip() or OTHER


def build_strata(categories: Sequence[Optional[str]], min_size: int = 20) -> List[str]:
    """Stratum label per item: its main category, with categories smaller than
    ``min_size`` pooled into ``"Other"``."""
    raw = [stratum_of(c) for c in categories]
    counts = Counter(raw)
    return [c if counts[c] >= min_size else OTHER for c in raw]


def neyman_allocation(
    sizes: Mapping[str, int],
    spreads: Mapping[str, float],
    budget: int,
    min_per_stratum: int = 1,
) -> Dict[str, int]:
    """Integer Neyman allocation with a per-stratum floor and cap N_h.

    Largest-remainder rounding; any budget freed by the cap is re-allocated
    proportionally among strata with room left. If the budget cannot give
    every stratum its floor, strata are served in order of N_h S_h.
    """
    strata = [h for h in sizes if sizes[h] > 0]
    budget = min(int(budget), sum(sizes[h] for h in strata))
    alloc = {h: 0 for h in sizes}
    if budget <= 0 or not strata:
        return alloc
    weight = {h: sizes[h] * max(float(spreads.get(h, 0.0)), 1e-9) for h in strata}

    floor = min(min_per_stratum, budget // len(strata)) if budget >= len(strata) else 0
    if floor == 0 and min_per_stratum > 0 and budget < len(strata):
        for h in sorted(strata, key=lambda g: -weight[g])[:budget]:
            alloc[h] = 1
        return alloc
    for h in strata:
        alloc[h] = min(floor, sizes[h])

    remaining = budget - sum(alloc.values())
    open_ = [h for h in strata if alloc[h] < sizes[h]]
    while remaining > 0 and open_:
        total = sum(weight[h] for h in open_)
        exact = {h: remaining * weight[h] / total for h in open_}
        add = {h: min(int(np.floor(exact[h])), sizes[h] - alloc[h]) for h in open_}
        given = sum(add.values())
        # Largest remainders get the leftover units.
        for h in sorted(open_, key=lambda g: -(exact[g] - np.floor(exact[g]))):
            if given >= remaining:
                break
            if alloc[h] + add[h] < sizes[h]:
                add[h] += 1
                given += 1
        if given == 0:
            break
        for h in open_:
            alloc[h] += add[h]
        remaining -= given
        open_ = [h for h in open_ if alloc[h] < sizes[h]]
    return alloc


def stratum_spreads(
    strata: Sequence[str],
    doubt: Sequence[float],
    spread: str = "bernoulli",
    observed_error: Optional[Mapping[str, float]] = None,
    observed_weight: float = 0.5,
) -> Dict[str, float]:
    """S_h per stratum from doubt scores (see module docstring).

    ``spread="bernoulli"``: sqrt(p (1 - p)), p = mean doubt.
    ``spread="std"``: standard deviation of the doubt scores.
    ``observed_error`` (per-stratum error rates from labelled items) is blended
    into p with ``observed_weight`` for the Bernoulli form.
    """
    by: Dict[str, List[float]] = defaultdict(list)
    for h, d in zip(strata, doubt):
        by[h].append(float(d))
    out = {}
    for h, ds in by.items():
        if spread == "std":
            out[h] = float(np.std(ds))
            continue
        p = float(np.mean(ds))
        if observed_error and h in observed_error:
            p = (1 - observed_weight) * p + observed_weight * float(observed_error[h])
        out[h] = float(np.sqrt(max(p * (1 - p), 0.0)))
    return out


def category_weights(categories: Iterable[Optional[str]], scheme: str = "uniform",
                     custom: Optional[Mapping[str, float]] = None) -> Dict[str, float]:
    """Per-category demand weight: uniform, 'share' (catalog share) or custom mapping."""
    counts = Counter(stratum_of(c) for c in categories)
    if scheme == "custom" and custom:
        return {c: float(custom.get(c, 1.0)) for c in counts}
    if scheme == "share":
        total = sum(counts.values())
        return {c: n / total for c, n in counts.items()}
    return {c: 1.0 for c in counts}


def demand_score(rating_number: Optional[int], category: Optional[str],
                 weights: Optional[Mapping[str, float]] = None) -> float:
    """Demand stand-in: log1p(rating_number) * category weight."""
    w = 1.0 if weights is None else float(weights.get(stratum_of(category), 1.0))
    return float(np.log1p(max(int(rating_number or 0), 0)) * w)


def prioritise(records: Sequence, weights: Optional[Mapping[str, float]] = None) -> List:
    """Records sorted by demand (highest first) -- stage 1 processing order."""
    return sorted(records, key=lambda r: -demand_score(r.rating_number, r.main_category, weights))
