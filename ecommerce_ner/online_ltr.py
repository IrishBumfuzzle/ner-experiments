"""Online learning to rank with top-k feedback.

Implementation of Chaudhuri & Tewari, "Online Learning to Rank with Top-k
Feedback", JMLR 18 (2017), arXiv:1608.06408.

Setting: each round the learner outputs a ranking of m items; the adversary
picks a relevance vector R in {0..n}^m, but only the relevances of the top-k
ranked items are revealed. Performance is still judged on the whole list.

``TopKFeedbackRanker``            Algorithm 1 (non-contextual, fixed items).
    Blocking + Follow-The-Perturbed-Leader. In each block of T/K rounds,
    ceil(m/k) random rounds are exploration rounds that put one "cell" of k
    items on top; the revealed relevances form an unbiased estimate of the
    block's average relevance vector (Lemma 7), which is cumulated and fed
    to FTPL. O(poly(m) T^{2/3}) regret for SumLoss / PairwiseLoss / DCG /
    Precision@n.

``ContextualTopKRanker``          Algorithm 2 (contextual, linear scorer).
    Online gradient descent on a ranking surrogate, where the gradient is
    replaced by an unbiased estimator built from top-k feedback on a list
    drawn from (1-gamma)*delta(argsort(Xw)) + gamma*Uniform(perms).
    Surrogates (Sec. 3.2): ``squared`` (k=1), ``kl`` (un-normalised ListNet,
    k=1), ``svm`` (RankSVM hinge, k=2), ``smoothdcg`` (SmoothDCG@1, k=1,
    non-convex, no guarantee). O(T^{2/3}) regret for the convex ones.

Baselines used in the paper's experiments: ``FullInfoFTPLRanker`` (FTPL
seeing the full R each round), ``FullInfoListNetRanker`` (OGD on ListNet
cross-entropy with full R), ``RandomRanker``.

Conventions: a permutation ``sigma`` is an array of item indices ordered by
rank (``sigma[0]`` is ranked first). ``ranks_of(sigma)`` gives the inverse,
1-based (the paper's sigma^{-1}).
"""

import logging
from typing import Callable, Optional, Sequence, Union

import numpy as np

logger = logging.getLogger(__name__)

CONTEXTUAL_SURROGATES = ("squared", "kl", "svm", "smoothdcg")
# Minimum top-k feedback each surrogate's gradient estimator needs (Lemmas 14-16).
MIN_FEEDBACK = {"squared": 1, "kl": 1, "svm": 2, "smoothdcg": 1}

Schedule = Union[float, Callable[[int], float]]


# ---------------------------------------------------------------------------
# Ranking measures (Sec. 2.2)
# ---------------------------------------------------------------------------

def ranks_of(sigma: np.ndarray) -> np.ndarray:
    """Inverse permutation, 1-based: ``ranks_of(sigma)[i]`` is item i's position."""
    ranks = np.empty(len(sigma), dtype=np.int64)
    ranks[np.asarray(sigma)] = np.arange(1, len(sigma) + 1)
    return ranks


def dcg_gain(R: np.ndarray) -> np.ndarray:
    """DCG gain transform g(r) = 2^r - 1 (identity for binary relevance)."""
    return np.power(2.0, np.asarray(R, dtype=float)) - 1.0


def sum_loss(sigma: np.ndarray, R: np.ndarray) -> float:
    """SumLoss(sigma, R) = sum_i sigma^{-1}(i) R(i). Same regret as PairwiseLoss (Eq. 2)."""
    return float(ranks_of(sigma) @ np.asarray(R, dtype=float))


def pairwise_loss(sigma: np.ndarray, R: np.ndarray) -> float:
    """Number of pairs where a less relevant item is ranked above a more relevant one."""
    r = np.asarray(R, dtype=float)[np.asarray(sigma)]
    return float(np.sum(np.triu(r[:, None] < r[None, :], k=1)))


def dcg(sigma: np.ndarray, R: np.ndarray, n: Optional[int] = None) -> float:
    """DCG, optionally cut off at the top n positions."""
    g = dcg_gain(R)[np.asarray(sigma)]
    if n is not None:
        g = g[:n]
    return float(np.sum(g / np.log2(np.arange(2, len(g) + 2))))


def ndcg(sigma: np.ndarray, R: np.ndarray, n: Optional[int] = None) -> float:
    """NDCG@n; 0 when no item is relevant."""
    ideal = dcg(np.argsort(-np.asarray(R, dtype=float), kind="stable"), R, n)
    return dcg(sigma, R, n) / ideal if ideal > 0 else 0.0


def precision_at_n(sigma: np.ndarray, R: np.ndarray, n: int) -> float:
    """Fraction of the top-n items with positive relevance."""
    return float(np.mean(np.asarray(R)[np.asarray(sigma)[:n]] > 0))


def _sort_desc(scores: np.ndarray) -> np.ndarray:
    """argsort descending; M(y) = argmin_sigma sigma^{-1}.y places the largest y first."""
    return np.argsort(-scores, kind="stable")


def _schedule(value: Schedule, t: int) -> float:
    return float(value(t)) if callable(value) else float(value)


# ---------------------------------------------------------------------------
# Algorithm 1 — non-contextual
# ---------------------------------------------------------------------------

class TopKFeedbackRanker:
    """Algorithm 1, RTop-kF (non-contextual) with FTPL as the full-information learner.

    Usage per round::

        sigma = ranker.rank()
        ranker.observe(R[sigma[:k]])   # relevances of the top-k items, in rank order

    Args:
        m: number of (fixed) items.
        k: feedback size (relevances of the top-k items are revealed).
        horizon: time horizon T.
        n_blocks: number of blocks K. Default is Corollary 9's rate
            m^{1/3} T^{2/3} / ceil(m/k)^{2/3}, capped so each block can fit its
            ceil(m/k) exploration rounds.
        epsilon: FTPL perturbation parameter; perturbations are drawn from
            Uniform[0, 1/epsilon]^m. Default ``epsilon_scale`` / sqrt(m K) (Corollary 9
            with constant 1; the paper leaves the constant open).
        epsilon_scale: constant in the default epsilon (1.0; for tuning).
        blocks_scale: multiplies the default number of blocks (1.0; for tuning).
        gain: ``"identity"`` for SumLoss / PairwiseLoss / Precision@n, ``"dcg"``
            to estimate g(R) = 2^R - 1 for multi-graded DCG (Sec. 2.7).
        exploit_rest: in exploration rounds, order the non-cell items by FTPL
            instead of arbitrarily (the paper allows any order below the top k).
    """

    def __init__(
        self,
        m: int,
        k: int,
        horizon: int,
        n_blocks: Optional[int] = None,
        epsilon: Optional[float] = None,
        gain: str = "identity",
        exploit_rest: bool = True,
        random_state: Optional[int] = None,
        epsilon_scale: float = 1.0,
        blocks_scale: float = 1.0,
    ):
        if not 1 <= k <= m:
            raise ValueError(f"k must be in [1, m], got k={k}, m={m}")
        if gain not in ("identity", "dcg"):
            raise ValueError(f"Unknown gain transform: {gain}")
        self.m, self.k, self.horizon = m, k, horizon
        self.n_cells = -(-m // k)
        max_blocks = horizon // self.n_cells
        if max_blocks < 1:
            raise ValueError(f"Horizon {horizon} too short for {self.n_cells} exploration rounds")
        if n_blocks is None:
            n_blocks = int(round(blocks_scale * m ** (1 / 3) * horizon ** (2 / 3) / self.n_cells ** (2 / 3)))
        self.n_blocks = int(np.clip(n_blocks, 1, max_blocks))
        self.epsilon = epsilon if epsilon is not None else epsilon_scale / np.sqrt(m * self.n_blocks)
        self.gain = gain
        self.exploit_rest = exploit_rest
        self.rng = np.random.default_rng(random_state)

        # Cells: items (0..k-1), (k..2k-1), ... (footnote 1 of the paper).
        self.cells = [np.arange(j * k, min((j + 1) * k, m)) for j in range(self.n_cells)]
        # Block boundaries (equal sized up to rounding).
        self.block_bounds = np.linspace(0, horizon, self.n_blocks + 1).astype(np.int64)

        self.s_hat = np.zeros(m)          # cumulated block estimates ŝ_i
        self.t = 0                        # rounds played so far
        self.block = -1
        self._explore_at: dict = {}       # round -> cell index for current block
        self._R_hat = np.zeros(m)
        self._pending: Optional[tuple] = None
        self.n_explore_rounds = 0

    def _start_block(self, i: int) -> None:
        lo, hi = self.block_bounds[i], self.block_bounds[i + 1]
        rounds = self.rng.choice(np.arange(lo, hi), size=self.n_cells, replace=False)
        self._explore_at = {int(r): j for j, r in enumerate(rounds)}
        self._R_hat = np.zeros(self.m)
        self.block = i

    def _end_block(self) -> None:
        self.s_hat += self._R_hat

    def ftpl_permutation(self) -> np.ndarray:
        """sigma = M(ŝ + p), p ~ Uniform[0, 1/epsilon]^m."""
        p = self.rng.uniform(0.0, 1.0 / self.epsilon, size=self.m)
        return _sort_desc(self.s_hat + p)

    def rank(self) -> np.ndarray:
        if self.t >= self.horizon:
            raise RuntimeError("Horizon exhausted")
        if self._pending is not None:
            raise RuntimeError("observe() must be called before the next rank()")
        block = int(np.searchsorted(self.block_bounds, self.t, side="right") - 1)
        if block != self.block:
            self._start_block(block)

        cell = self._explore_at.get(self.t)
        if cell is None:
            sigma = self.ftpl_permutation()
        else:
            top = self.rng.permutation(self.cells[cell])
            rest_order = self.ftpl_permutation() if self.exploit_rest else self.rng.permutation(self.m)
            rest = rest_order[~np.isin(rest_order, top)]
            sigma = np.concatenate([top, rest])
            self.n_explore_rounds += 1
        self._pending = (sigma, cell)
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        """Feed back the relevances of the top-k items of the last ranking, in rank order."""
        if self._pending is None:
            raise RuntimeError("rank() must be called before observe()")
        sigma, cell = self._pending
        self._pending = None
        if cell is not None:
            items = sigma[: len(self.cells[cell])]
            rel = np.asarray(top_k_relevances, dtype=float)[: len(items)]
            self._R_hat[items] = dcg_gain(rel) if self.gain == "dcg" else rel
        self.t += 1
        if self.t == self.block_bounds[self.block + 1]:
            self._end_block()


class FullInfoFTPLRanker:
    """FTPL with full relevance vector feedback each round (paper's Fig. 3 baseline).

    Default epsilon = ``epsilon_scale`` / sqrt(m T), with ``epsilon_scale`` = 1.
    """

    def __init__(self, m: int, horizon: int, epsilon: Optional[float] = None,
                 gain: str = "identity", random_state: Optional[int] = None,
                 epsilon_scale: float = 1.0):
        self.m = m
        self.epsilon = epsilon if epsilon is not None else epsilon_scale / np.sqrt(m * horizon)
        self.gain = gain
        self.s = np.zeros(m)
        self.rng = np.random.default_rng(random_state)

    def rank(self) -> np.ndarray:
        return _sort_desc(self.s + self.rng.uniform(0.0, 1.0 / self.epsilon, size=self.m))

    def observe_full(self, R: np.ndarray) -> None:
        self.s += dcg_gain(R) if self.gain == "dcg" else np.asarray(R, dtype=float)


# ---------------------------------------------------------------------------
# Algorithm 2 — contextual
# ---------------------------------------------------------------------------

def _softmax(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - np.max(v))
    return e / e.sum()


def _project_ball(w: np.ndarray, radius: float) -> np.ndarray:
    """Euclidean projection onto {||w|| <= radius}; raises instead of returning NaN/inf weights.

    The norm is computed on w / max|w| so that it cannot overflow for large finite w.
    """
    if not np.all(np.isfinite(w)):
        raise FloatingPointError("OGD update produced non-finite weights (diverged); "
                                 "normalise the features (e.g. --letor-normalize query)")
    scale = float(np.max(np.abs(w))) if w.size else 0.0
    if scale == 0.0:
        return w
    norm = scale * float(np.linalg.norm(w / scale))
    return w if norm <= radius else w * (radius / norm)


class ContextualTopKRanker:
    """Algorithm 2, RTop-kF (contextual): OGD with unbiased top-k gradient estimates.

    Usage per round::

        sigma = ranker.rank(X)          # X: (m, d) feature matrix of this round's list
        ranker.observe(R[sigma[:k]])     # relevances of the top-k presented items

    Args:
        d: feature dimension.
        surrogate: one of ``CONTEXTUAL_SURROGATES``.
        k: feedback size; defaults to the minimum the surrogate needs.
        radius: U, radius of the Euclidean ball w is projected onto.
        eta: learning rate, constant or ``t -> eta_t`` (t is 1-based).
            Paper's experiments: 0.01 / t^{2/3}.
        gamma: exploration probability, constant or ``t -> gamma_t``, in (0, 1/2).
            Paper's experiments: 0.1 / t^{1/3}.
        smoothing: SmoothDCG temperature epsilon (paper: 0.01).
        practical_denominator: on a top-item mismatch the exact probability is
            gamma/m (or gamma/(m(m-1)) for pairs), which makes the estimator
            explode; the paper's experiments replace it with gamma (Sec. 4.2).
            This biases the estimator but was what they ran.

    Every estimator reads only the first ``MIN_FEEDBACK[surrogate]`` revealed values
    (top-1, or the top-2 pair for ``svm``), whatever ``k`` is; ``feedback_used`` records
    this so a benchmark at k = 5 can report it (the k = 1 / k = 5 runs are identical).
    Lists shorter than that (a 1-document query for ``svm``) give a zero gradient.
    The ``kl`` step is taken in the log domain and every update is checked for
    finiteness (``_project_ball``), so divergence raises instead of freezing w at NaN.
    """

    def __init__(
        self,
        d: int,
        surrogate: str = "squared",
        k: Optional[int] = None,
        radius: float = 10.0,
        eta: Schedule = lambda t: 0.01 / t ** (2 / 3),
        gamma: Schedule = lambda t: 0.1 / t ** (1 / 3),
        smoothing: float = 0.01,
        practical_denominator: bool = True,
        random_state: Optional[int] = None,
    ):
        if surrogate not in CONTEXTUAL_SURROGATES:
            raise ValueError(f"Unknown surrogate {surrogate!r}; choose from {CONTEXTUAL_SURROGATES}")
        self.surrogate = surrogate
        self.k = k if k is not None else MIN_FEEDBACK[surrogate]
        if self.k < MIN_FEEDBACK[surrogate]:
            raise ValueError(f"{surrogate} needs top-{MIN_FEEDBACK[surrogate]} feedback, got k={self.k}")
        self.feedback_used = MIN_FEEDBACK[surrogate]
        self.w = np.zeros(d)
        self.radius = radius
        self.eta, self.gamma = eta, gamma
        self.smoothing = smoothing
        self.practical_denominator = practical_denominator
        self.rng = np.random.default_rng(random_state)
        self.t = 0
        self._pending: Optional[tuple] = None

    def scores(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w

    def rank(self, X: np.ndarray) -> np.ndarray:
        if self._pending is not None:
            raise RuntimeError("observe() must be called before the next rank()")
        self.t += 1
        gamma = _schedule(self.gamma, self.t)
        s = self.scores(X)
        sigma_det = _sort_desc(s)
        if self.rng.random() < gamma:
            sigma = _sort_desc(self.rng.uniform(0.0, 1.0, size=len(s)))
        else:
            sigma = sigma_det
        self._pending = (X, s, sigma_det, sigma, gamma)
        return sigma

    # p(j1) and p(j1, j2) under P_t = (1-gamma) I(sigma = sigma_det) + gamma/m!  (Sec. 3.3)
    def _p1(self, j: int, sigma_det: np.ndarray, gamma: float, m: int) -> float:
        if j == sigma_det[0]:
            return 1.0 - gamma + gamma / m
        return gamma if self.practical_denominator else gamma / m

    def _p2(self, j1: int, j2: int, sigma_det: np.ndarray, gamma: float, m: int) -> float:
        if j1 == sigma_det[0] and j2 == sigma_det[1]:
            return 1.0 - gamma + gamma / (m * (m - 1))
        return gamma if self.practical_denominator else gamma / (m * (m - 1))

    def _kl_scaled(self, X, s, sigma_det, sigma, gamma, rel):
        """KL estimator as (c, z') with z̃ = e^c z' (log-domain form; see ``gradient_estimate``)."""
        a = int(sigma[0])
        c = float(max(np.max(s), rel[0]))
        g = np.exp(s - c)
        g[a] -= np.exp(rel[0] - c) / self._p1(a, sigma_det, gamma, len(s))
        return c, X.T @ g

    def gradient_estimate(self, X, s, sigma_det, sigma, gamma, rel) -> np.ndarray:
        """z̃_t = X^T (unbiased estimate of grad_s phi(s, R)), from the revealed top-k."""
        m = len(s)
        grad_s = np.zeros(m)
        if m < MIN_FEEDBACK[self.surrogate]:
            return X.T @ grad_s          # no top-2 pair in a 1-document list: zero gradient
        a = int(sigma[0])
        if self.surrogate == "squared":
            # phi = ||s - R||^2, grad = 2(s - R); R̃ = R(a) e_a / p(a)
            grad_s = 2.0 * s
            grad_s[a] -= 2.0 * rel[0] / self._p1(a, sigma_det, gamma, m)
        elif self.surrogate == "kl":
            # phi_KL gradient = sum_i (e^{s_i} - e^{R_i}) e_i. Only e^{R} is unobserved:
            # keep e^{s} exact and importance-weight e^{R(a)} e_a / p(a), as for squared.
            # (Weighting the known e^{s} term too is also unbiased under the exact
            # denominators, but only ever moves the top item's score, so it doesn't learn.)
            # Computed as e^c X^T g with g = e^{s - c} - ..., c = max(s, R(a)), so that the
            # direction never overflows; the result itself is inf only if e^c is (see observe()).
            c, zp = self._kl_scaled(X, s, sigma_det, sigma, gamma, rel)
            with np.errstate(over="ignore"):
                return np.exp(c) * zp
        elif self.surrogate == "svm":
            # h(i,j) = I(R_i > R_j) I(1 + s_j > s_i) (e_j - e_i), from the top-2 pair
            b = int(sigma[1])
            ra, rb = rel[0], rel[1]
            if ra > rb and 1.0 + s[b] > s[a]:
                grad_s[b] += 1.0
                grad_s[a] -= 1.0
            elif rb > ra and 1.0 + s[a] > s[b]:
                grad_s[a] += 1.0
                grad_s[b] -= 1.0
            denom = self._p2(a, b, sigma_det, gamma, m) + self._p2(b, a, sigma_det, gamma, m)
            grad_s /= denom
        elif self.surrogate == "smoothdcg":
            # Minimise -SmoothDCG@1 = -sum_i G(R_i) softmax(s/eps)_i.
            # h_i = -G(R_i) (1/eps) q_i (e_i - q), q = softmax(s/eps).
            q = _softmax(s / self.smoothing)
            h = q[a] * (np.eye(m)[a] - q) / self.smoothing
            grad_s = -dcg_gain(rel[0]) * h / self._p1(a, sigma_det, gamma, m)
        return X.T @ grad_s

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        if self._pending is None:
            raise RuntimeError("rank() must be called before observe()")
        X, s, sigma_det, sigma, gamma = self._pending
        self._pending = None
        rel = np.asarray(top_k_relevances, dtype=float)
        m = len(s)
        if len(rel) < min(self.k, m):
            raise ValueError(f"Expected {min(self.k, m)} relevances, got {len(rel)}")
        if m < MIN_FEEDBACK[self.surrogate]:
            # A list shorter than the estimator's feedback size (svm on a 1-document query):
            # there is no pair that could be misordered, so the surrogate's gradient is 0.
            return
        eta = _schedule(self.eta, self.t)
        if self.surrogate == "kl":
            # Log-domain step: e^{s} overflows on unnormalised features (MSLR raw counts);
            # w - eta e^c z' is formed without materialising e^c.
            c, zp = self._kl_scaled(X, s, sigma_det, sigma, gamma, rel)
            nz = float(np.linalg.norm(zp))
            if nz == 0.0 or eta == 0.0:
                w = self.w
            else:
                log_step = np.log(eta) + c + np.log(nz)            # log ||eta z̃||
                if log_step > np.log(self.radius + np.linalg.norm(self.w)) + 37.0:
                    # The step exceeds ||w|| by > e^37 (~1e16 > 1/machine-eps), so the
                    # projection of w - eta z̃ is -radius z'/||z'|| to machine precision.
                    w = -self.radius * zp / nz
                else:
                    w = self.w - np.exp(log_step) * (zp / nz)
        else:
            w = self.w - eta * self.gradient_estimate(X, s, sigma_det, sigma, gamma, rel)
        self.w = _project_ball(w, self.radius)


class FullInfoListNetRanker:
    """Online ListNet (OGD on top-1 cross-entropy) with full relevance feedback."""

    def __init__(self, d: int, radius: float = 10.0,
                 eta: Schedule = lambda t: 0.01 / t ** 0.5):
        self.w = np.zeros(d)
        self.radius = radius
        self.eta = eta
        self.t = 0
        self._X: Optional[np.ndarray] = None

    def rank(self, X: np.ndarray) -> np.ndarray:
        self.t += 1
        self._X = X
        return _sort_desc(X @ self.w)

    def observe_full(self, R: np.ndarray) -> None:
        X = self._X
        grad_s = _softmax(X @ self.w) - _softmax(np.asarray(R, dtype=float))
        w = self.w - _schedule(self.eta, self.t) * (X.T @ grad_s)
        self.w = _project_ball(w, self.radius)


class RandomRanker:
    """Uniformly random ranking every round; receives no feedback."""

    def __init__(self, random_state: Optional[int] = None):
        self.rng = np.random.default_rng(random_state)

    def rank(self, X_or_m) -> np.ndarray:
        m = X_or_m if isinstance(X_or_m, (int, np.integer)) else len(X_or_m)
        return self.rng.permutation(m)
