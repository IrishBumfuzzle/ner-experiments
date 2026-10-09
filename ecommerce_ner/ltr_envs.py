"""Environments, top-k feedback guard and regret bookkeeping for the Level-1 benchmark.

Non-contextual environments (fixed m items; ``sample(T, rng)`` gives a (T, m) relevance matrix):

``PaperE1Env``     E1, Chaudhuri & Tewari (JMLR 2017) Sec. 4.1: m = 20 items, a "true"
                   binary relevance vector with 5 relevant items, and T corrupted copies
                   in which each entry is flipped independently with a "small
                   probability". The paper gives no value for it; we assume 0.05.
``StochasticEnv``  E2: i.i.d. relevances with fixed per-item means, Bernoulli
                   (binary) or Binomial(max_grade, mean) (graded).
``SwitchingEnv``   E3a: piecewise-constant preferences. The relevant set is redrawn
                   at ``n_segments - 1`` evenly spaced change points, with E1-style flips.
``DriftingEnv``    E3b: a bump of attractive items whose centre moves smoothly around
                   the item circle, so preferences drift continuously.

Contextual environments (``reset(rng)`` then ``sample_round(rng) -> (X, R)``):

``SyntheticLinearEnv``  E4 synthetic: X ~ N(0, I_d), latent z = X w* (w* ~ N(0, I/d)),
                        R = number of thresholds that z + noise exceeds.
``LetorEnv``            E4: LETOR 4.0 (MQ2007/MQ2008) and MSLR-WEB10K/30K svmlight files
                        (``Fold*/{train,vali,test}.txt``). Each round is one query drawn
                        uniformly. Nothing is downloaded; the files must already exist.

``TopKFeedbackGuard`` is the only channel from environment to learner. It asks for the
learner's ranking, hands the learner only ``R[sigma[:k]]`` (as a read-only copy), and
counts every revealed value. ``FeedbackLeakError`` is raised on any attempt to
deliver more. Full-information baselines (FTPL / ListNet with ``observe_full``) are
allowed only when flagged, and are counted separately.

Regret: ``HindsightRegret`` (non-contextual) compares the learner with the best
*fixed* ranking in hindsight. DCG, SumLoss and Precision@n are all linear in a
per-item transform of R, f(sigma) . u(R), so the best fixed ranking sorts items
by cumulative u, with u = 2^R - 1 (DCG), R (SumLoss) or 1[R > 0] (Precision@n).
``OracleRegret`` (contextual) compares with the per-round ideal ranking (sort by
the true R_t). The best fixed linear scorer in hindsight has no closed form, so
this is a dynamic-oracle regret that upper-bounds the fixed-comparator one.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from ecommerce_ner.online_ltr import dcg_gain

logger = logging.getLogger(__name__)

MEASURES = ("dcg", "sumloss", "precision")


# ---------------------------------------------------------------------------
# Non-contextual environments
# ---------------------------------------------------------------------------

@dataclass
class PaperE1Env:
    """E1: flipped copies of a fixed binary relevance vector (paper Sec. 4.1)."""

    m: int = 20
    n_relevant: int = 5
    flip_prob: float = 0.05
    max_grade: int = 1
    name: str = "e1"

    def sample(self, horizon: int, rng: np.random.Generator) -> np.ndarray:
        true = np.zeros(self.m, dtype=np.int8)
        true[rng.choice(self.m, self.n_relevant, replace=False)] = 1
        flips = rng.random((horizon, self.m)) < self.flip_prob
        return np.where(flips, 1 - true, true).astype(np.int8)


@dataclass
class StochasticEnv:
    """E2: i.i.d. relevances with fixed means (Bernoulli, or Binomial(max_grade, mean) if graded).

    Default means: ``n_good`` items with mean ~ U(0.5, 0.9), the rest ~ U(0.0, 0.3),
    drawn per seed.
    """

    m: int = 20
    n_good: int = 5
    means: Optional[np.ndarray] = None
    max_grade: int = 1
    name: str = "e2"

    def item_means(self, rng: np.random.Generator) -> np.ndarray:
        if self.means is not None:
            return np.asarray(self.means, dtype=float)
        mu = rng.uniform(0.0, 0.3, size=self.m)
        good = rng.choice(self.m, self.n_good, replace=False)
        mu[good] = rng.uniform(0.5, 0.9, size=self.n_good)
        return mu

    def sample(self, horizon: int, rng: np.random.Generator) -> np.ndarray:
        mu = self.item_means(rng)
        return rng.binomial(self.max_grade, np.broadcast_to(mu, (horizon, self.m))).astype(np.int8)


@dataclass
class SwitchingEnv:
    """E3a: the relevant set switches abruptly at ``n_segments - 1`` evenly spaced times."""

    m: int = 20
    n_relevant: int = 5
    n_segments: int = 4
    flip_prob: float = 0.05
    max_grade: int = 1
    name: str = "e3_switch"

    def sample(self, horizon: int, rng: np.random.Generator) -> np.ndarray:
        bounds = np.linspace(0, horizon, self.n_segments + 1).astype(int)
        R = np.empty((horizon, self.m), dtype=np.int8)
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            true = np.zeros(self.m, dtype=np.int8)
            true[rng.choice(self.m, self.n_relevant, replace=False)] = 1
            flips = rng.random((hi - lo, self.m)) < self.flip_prob
            R[lo:hi] = np.where(flips, 1 - true, true)
        return R


@dataclass
class DriftingEnv:
    """E3b: Bernoulli relevances whose means drift continuously.

    mu_i(t) = lo + (hi - lo) exp(-dist(i, c_t)^2 / (2 width^2)), where c_t moves
    ``n_cycles`` times around the item circle over the horizon (dist is circular).
    The item order on the circle is a random permutation per seed.
    """

    m: int = 20
    width: float = 2.5
    n_cycles: float = 0.5
    lo: float = 0.05
    hi: float = 0.9
    max_grade: int = 1
    name: str = "e3_drift"

    def means(self, horizon: int, rng: np.random.Generator) -> np.ndarray:
        pos = rng.permutation(self.m).astype(float)
        centre = (self.m * self.n_cycles * np.arange(horizon) / horizon)[:, None]
        diff = np.abs(pos[None, :] - centre) % self.m
        dist = np.minimum(diff, self.m - diff)
        return self.lo + (self.hi - self.lo) * np.exp(-dist ** 2 / (2 * self.width ** 2))

    def sample(self, horizon: int, rng: np.random.Generator) -> np.ndarray:
        return (rng.random((horizon, self.m)) < self.means(horizon, rng)).astype(np.int8)


# ---------------------------------------------------------------------------
# Contextual environments
# ---------------------------------------------------------------------------

@dataclass
class SyntheticLinearEnv:
    """E4 synthetic: R = #{thresholds < X w* + noise}, X ~ N(0, I_d), w* ~ N(0, I/d) per seed."""

    d: int = 10
    m: int = 20
    max_grade: int = 2
    noise: float = 0.1
    thresholds: Optional[Tuple[float, ...]] = None
    name: str = "e4_synthetic"
    w_star: Optional[np.ndarray] = field(default=None, repr=False)

    def reset(self, rng: np.random.Generator) -> None:
        self.w_star = rng.normal(size=self.d) / np.sqrt(self.d)

    def sample_round(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        if self.w_star is None:
            self.reset(rng)
        X = rng.normal(size=(self.m, self.d))
        z = X @ self.w_star + self.noise * rng.normal(size=self.m)
        thr = self.thresholds or tuple(0.5 + np.arange(self.max_grade))
        return X, np.searchsorted(np.asarray(thr), z, side="left").astype(float)


@dataclass
class LetorDataset:
    """Dense query-grouped LETOR data: rows of query q are ``X[offsets[q]:offsets[q+1]]``."""

    X: np.ndarray
    y: np.ndarray
    qids: np.ndarray        # one qid per query, in file order
    offsets: np.ndarray     # (n_queries + 1,)

    @property
    def n_queries(self) -> int:
        return len(self.qids)

    def query(self, q: int) -> Tuple[np.ndarray, np.ndarray]:
        lo, hi = self.offsets[q], self.offsets[q + 1]
        return self.X[lo:hi], self.y[lo:hi]


def load_letor(path: Union[str, Path], n_features: Optional[int] = None,
               normalize: str = "none") -> LetorDataset:
    """Parse a LETOR / MSLR svmlight file (``rel qid:q 1:v 2:v ... #comment``).

    ``normalize="query"`` min-max scales each feature within each query (LETOR 4.0
    ships query-level-normalised files already; MSLR does not).
    """
    from sklearn.datasets import load_svmlight_file

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"LETOR file not found: {path}")
    X, y, qid = load_svmlight_file(str(path), n_features=n_features, query_id=True, zero_based=False)
    X = np.asarray(X.todense(), dtype=np.float32)
    # Group rows by query, queries in order of first appearance, rows in file order.
    _, first_idx, inverse = np.unique(qid, return_index=True, return_inverse=True)
    appearance = np.argsort(np.argsort(first_idx))
    order = np.argsort(appearance[inverse], kind="stable")
    X, y, qid = X[order], y[order].astype(np.int64), qid[order]
    change = np.flatnonzero(np.diff(qid)) + 1
    offsets = np.concatenate([[0], change, [len(qid)]])
    if normalize == "query":
        for lo, hi in zip(offsets[:-1], offsets[1:]):
            block = X[lo:hi]
            span = block.max(axis=0) - block.min(axis=0)
            X[lo:hi] = np.divide(block - block.min(axis=0), span, out=np.zeros_like(block), where=span > 0)
    elif normalize != "none":
        raise ValueError(f"Unknown normalize={normalize!r}")
    return LetorDataset(X=X, y=y, qids=qid[offsets[:-1]], offsets=offsets)


def find_letor_file(root: Union[str, Path], dataset: str = "MQ2007", fold: int = 1,
                    split: str = "train") -> Path:
    """Locate ``<root>/<dataset>/Fold<fold>/<split>.txt`` (also accepts root already = dataset dir)."""
    root = Path(root)
    candidates = [root / dataset / f"Fold{fold}" / f"{split}.txt", root / f"Fold{fold}" / f"{split}.txt"]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"No {split}.txt for {dataset} Fold{fold} under {root} (tried {candidates})")


@dataclass
class LetorEnv:
    """E4: each round draws a query uniformly at random; X, R are its documents.

    ``max_docs`` subsamples queries with more documents; ``skip_all_zero`` drops
    queries without any relevant document.
    """

    data: LetorDataset
    max_docs: Optional[int] = None
    skip_all_zero: bool = False
    name: str = "e4_letor"

    def __post_init__(self):
        self.d = self.data.X.shape[1]
        self.max_grade = int(max(1, self.data.y.max()))
        q = np.arange(self.data.n_queries)
        if self.skip_all_zero:
            q = np.array([i for i in q if self.data.query(i)[1].max() > 0])
        self._queries = q

    def reset(self, rng: np.random.Generator) -> None:
        pass

    def sample_round(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        X, y = self.data.query(int(rng.choice(self._queries)))
        if self.max_docs is not None and len(y) > self.max_docs:
            keep = np.sort(rng.choice(len(y), self.max_docs, replace=False))
            X, y = X[keep], y[keep]
        return X.astype(float), y.astype(float)


NONCONTEXTUAL_ENVS = {"e1": PaperE1Env, "e2": StochasticEnv, "e3_switch": SwitchingEnv,
                      "e3_drift": DriftingEnv}
CONTEXTUAL_ENVS = ("e4_synthetic", "e4_letor")


# ---------------------------------------------------------------------------
# Top-k feedback guard
# ---------------------------------------------------------------------------

class FeedbackLeakError(AssertionError):
    """A learner was offered more than the relevances of its own top-k items."""


def validate_permutation(sigma, m: int) -> np.ndarray:
    sigma = np.asarray(sigma)
    if sigma.shape != (m,) or not np.array_equal(np.sort(sigma), np.arange(m)):
        raise ValueError(f"Learner returned an invalid permutation of {m} items: {sigma}")
    return sigma


class TopKFeedbackGuard:
    """Hands a learner only ``R[sigma[:k]]`` for its own ``sigma``; counts and checks every value.

    Args:
        learner: object with ``rank()`` / ``rank(X)`` and ``observe(top_k)``, or
            ``observe_full(R)`` for full-information baselines.
        k: feedback budget per round.
        contextual: call ``rank(X)`` instead of ``rank()``.
        full_info: allow ``observe_full``. None means auto: True iff the learner
            has ``observe_full`` and no ``observe``.

    A learner may declare ``feedback_used`` (int): how many of the revealed top-k values
    its update actually reads (Algorithm 2 reads 1, or 2 for ``svm``). ``summary()``
    then reports ``used_total`` next to ``revealed_total``, so an arm run at k = 5 that
    learns from the top-1 value is not counted as having had 5 labels per round.
    """

    def __init__(self, learner, k: int, contextual: bool = False, full_info: Optional[bool] = None):
        self.learner, self.k, self.contextual = learner, int(k), contextual
        if full_info is None:
            full_info = hasattr(learner, "observe_full") and not hasattr(learner, "observe")
        self.full_info = bool(full_info)
        learner_k = getattr(learner, "k", None)
        if not self.full_info and learner_k is not None and learner_k > self.k:
            raise FeedbackLeakError(f"Learner expects top-{learner_k} feedback but the budget is k={self.k}")
        self.n_rounds = 0
        self.n_revealed = 0
        self.max_revealed = 0
        self.n_full_info_rounds = 0
        used = getattr(learner, "feedback_used", None)
        self.feedback_used = self.k if used is None else min(int(used), self.k)
        self.n_used = 0

    def reveal(self, sigma: np.ndarray, R: np.ndarray) -> np.ndarray:
        """The feedback for ranking ``sigma``: a read-only copy of R[sigma[:k]]."""
        values = np.array(np.asarray(R)[np.asarray(sigma)[: self.k]], dtype=float)
        values.flags.writeable = False
        return values

    def check(self, sigma: np.ndarray, R: np.ndarray, values) -> None:
        """Assert ``values`` is at most the top-k prefix of the learner's own ranking."""
        values = np.asarray(values, dtype=float)
        n = len(values)
        if n > self.k:
            raise FeedbackLeakError(f"{n} relevances offered, budget is k={self.k}")
        if not np.array_equal(values, np.asarray(R, dtype=float)[np.asarray(sigma)[:n]]):
            raise FeedbackLeakError("Offered values are not the relevances of the learner's own top-k")
        self.n_revealed += n
        self.max_revealed = max(self.max_revealed, n)

    def play(self, R: np.ndarray, X: Optional[np.ndarray] = None) -> np.ndarray:
        """One round: rank, reveal top-k (or the full vector for flagged baselines), return sigma."""
        m = len(R)
        sigma = self.learner.rank(X) if self.contextual else self.learner.rank()
        sigma = validate_permutation(sigma, m)
        self.n_rounds += 1
        if self.full_info:
            self.n_full_info_rounds += 1
            self.learner.observe_full(np.array(R, dtype=float))
        elif hasattr(self.learner, "observe"):
            values = self.reveal(sigma, R)
            self.check(sigma, R, values)
            self.n_used += min(len(values), self.feedback_used)
            self.learner.observe(values)
        return sigma

    def summary(self) -> Dict[str, Union[int, bool]]:
        return {"k": self.k, "full_info": self.full_info, "rounds": self.n_rounds,
                "revealed_total": self.n_revealed, "max_revealed_per_round": self.max_revealed,
                "feedback_used_per_round": self.feedback_used, "used_total": self.n_used,
                "full_info_rounds": self.n_full_info_rounds}


# ---------------------------------------------------------------------------
# Regret bookkeeping
# ---------------------------------------------------------------------------

def _discounts(m: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(2, m + 2))


def round_values(sigma: np.ndarray, R: np.ndarray, precision_n: int, ndcg_n: int = 10) -> Dict[str, float]:
    """DCG, SumLoss, Precision@n and NDCG@ndcg_n of one shown list."""
    r = np.asarray(R, dtype=float)[np.asarray(sigma)]
    g = dcg_gain(r)
    disc = _discounts(len(r))
    ideal = np.sort(g)[::-1][:ndcg_n] @ disc[:ndcg_n]
    return {
        "dcg": float(g @ disc),
        "sumloss": float(np.arange(1, len(r) + 1) @ r),
        "precision": float(np.mean(r[:precision_n] > 0)),
        "ndcg10": float(g[:ndcg_n] @ disc[: len(g[:ndcg_n])] / ideal) if ideal > 0 else 0.0,
    }


def ideal_values(R: np.ndarray, precision_n: int) -> Dict[str, float]:
    """Values of the per-round ideal ranking (sort by R descending)."""
    return round_values(np.argsort(-np.asarray(R, dtype=float), kind="stable"), R, precision_n)


class HindsightRegret:
    """Cumulative regret against the best fixed ranking in hindsight (non-contextual).

    With U_t = sum_{s<=t} u(R_s): best DCG = sort_desc(U^dcg) . discounts,
    best SumLoss = sort_desc(U^sum) . (1..m), best Precision@n = top-n sum of U^prec / n.
    Regret is gain_best - gain_learner (DCG, Precision@n) and loss_learner - loss_best (SumLoss).
    """

    def __init__(self, m: int, precision_n: int = 5):
        self.m, self.precision_n = m, min(precision_n, m)
        self.U = {meas: np.zeros(m) for meas in MEASURES}
        self.learner = {meas: 0.0 for meas in MEASURES}
        self.ndcg_sum = 0.0
        self.t = 0

    def update(self, sigma: np.ndarray, R: np.ndarray) -> Dict[str, float]:
        R = np.asarray(R, dtype=float)
        v = round_values(sigma, R, self.precision_n)
        self.U["dcg"] += dcg_gain(R)
        self.U["sumloss"] += R
        self.U["precision"] += R > 0
        for meas in MEASURES:
            self.learner[meas] += v[meas]
        self.ndcg_sum += v["ndcg10"]
        self.t += 1
        return v

    def best(self) -> Dict[str, float]:
        disc = _discounts(self.m)
        return {
            "dcg": float(np.sort(self.U["dcg"])[::-1] @ disc),
            "sumloss": float(np.sort(self.U["sumloss"])[::-1] @ np.arange(1, self.m + 1)),
            "precision": float(np.sort(self.U["precision"])[::-1][: self.precision_n].sum() / self.precision_n),
        }

    def regret(self) -> Dict[str, float]:
        b = self.best()
        return {"dcg": b["dcg"] - self.learner["dcg"],
                "sumloss": self.learner["sumloss"] - b["sumloss"],
                "precision": b["precision"] - self.learner["precision"]}


class OracleRegret:
    """Cumulative regret against the per-round ideal ranking (contextual; variable list sizes)."""

    def __init__(self, precision_n: int = 5):
        self.precision_n = precision_n
        self.cum = {meas: 0.0 for meas in MEASURES}
        self.ndcg_sum = 0.0
        self.t = 0

    def update(self, sigma: np.ndarray, R: np.ndarray) -> Dict[str, float]:
        n = min(self.precision_n, len(R))
        v = round_values(sigma, R, n)
        best = ideal_values(R, n)
        self.cum["dcg"] += best["dcg"] - v["dcg"]
        self.cum["sumloss"] += v["sumloss"] - best["sumloss"]
        self.cum["precision"] += best["precision"] - v["precision"]
        self.ndcg_sum += v["ndcg10"]
        self.t += 1
        return v

    def regret(self) -> Dict[str, float]:
        return dict(self.cum)


def make_env(name: str, **kwargs):
    """Environment by benchmark name: e1, e2, e3_switch, e3_drift, e4_synthetic, e4_letor.

    ``e4_letor`` takes ``letor_dir``, ``dataset``, ``fold``, ``split``, ``normalize``,
    ``max_docs``, ``skip_all_zero``.
    """
    if name in NONCONTEXTUAL_ENVS:
        return NONCONTEXTUAL_ENVS[name](**kwargs)
    if name == "e4_synthetic":
        return SyntheticLinearEnv(**kwargs)
    if name == "e4_letor":
        path = find_letor_file(kwargs.pop("letor_dir"), kwargs.pop("dataset", "MQ2007"),
                               kwargs.pop("fold", 1), kwargs.pop("split", "train"))
        data = load_letor(path, normalize=kwargs.pop("normalize", "none"))
        return LetorEnv(data, name=f"e4_letor[{path.parent.parent.name}]", **kwargs)
    raise ValueError(f"Unknown environment {name!r}")


def is_contextual(env) -> bool:
    return hasattr(env, "sample_round")


__all__: List[str] = [
    "PaperE1Env", "StochasticEnv", "SwitchingEnv", "DriftingEnv", "SyntheticLinearEnv",
    "LetorDataset", "LetorEnv", "load_letor", "find_letor_file", "make_env", "is_contextual",
    "TopKFeedbackGuard", "FeedbackLeakError", "validate_permutation", "HindsightRegret",
    "OracleRegret", "round_values", "ideal_values", "MEASURES",
]
