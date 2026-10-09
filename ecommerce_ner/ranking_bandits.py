"""Baseline online-ranking arms for the Level-1 top-k-feedback benchmark.

Every arm follows the protocol of ``online_ltr``::

    sigma = arm.rank()        # non-contextual   (arm.rank(X) for contextual arms)
    arm.observe(R[sigma[:k]])  # relevances of the top-k items, in rank order

``sigma`` is a full permutation of the round's items (``sigma[0]`` ranked first);
the whole list is scored, but only its top k is ever observed.

Adapting click-model bandits to *top-k relevance feedback*
----------------------------------------------------------
Chaudhuri & Tewari (JMLR 2017) reveal the exact relevances of the top-k items
and nothing below. In click-model terms this is a model in which positions
1..k are examined with probability 1 and positions > k never, and the
"click" at position l is the relevance itself (scaled to [0, 1] by
``max_grade``). Relevance does not depend on position, so under stochastic
relevances the optimal list sorts items by mean relevance (for DCG, SumLoss
and Precision@n alike). Per arm:

* ``EpsilonGreedyRanker``: per-item empirical means from every revealed
  top-k relevance; with probability epsilon a uniformly random k-set goes on top.
* ``CascadeUCB1Ranker`` / ``CascadeKLUCBRanker`` (Kveton et al., ICML 2015):
  the cascade model updates items up to the first click; with every top-k
  position examined, all k displayed items are updated (the cascade with no
  stopping). Indices: w + sqrt(1.5 log t / T(e)) and the KL-UCB index with
  exploration level log t + 3 log log t.
* ``PBMUCBRanker`` (Lagree, Vernade & Cappe, NeurIPS 2016): position-based
  model with kappa_l = 1 for l <= k and 0 below, so tilde N = N and the
  PBM-UCB index S/tilde N + sqrt(N/tilde N) sqrt(delta / (2 tilde N)),
  delta = (1 + eps) log t, reduces to a UCB1-style index. Under exact top-k
  feedback PBM-UCB and CascadeUCB1 differ only in the exploration constant.
* ``TopRankRanker`` (Lattimore, Kveton, Li & Szepesvari, NeurIPS 2018):
  Algorithm 1 verbatim with display length K = k. Positions > k have zero
  examination, which TopRank's Assumption 1 allows, so those items count
  as not clicked (C = 0) in the in-block pairwise statistics.
* ``RankedBanditsRanker`` (Radlinski, Kleinberg & Joachims, ICML 2008): RBA
  with one Exp3 instance per slot 1..k. The simulated user clicks the first
  item with positive relevance in the revealed top k (``reward="first_click"``,
  the paper's abandonment objective). ``reward="relevance"`` rewards each
  slot with its own item's relevance instead, which targets DCG.
* ``NeighborhoodWatchPrecisionRanker`` (Zhang & Tewari, arXiv:2309.02425, Algorithm 1):
  NEIGHBORHOODWATCH2 on the reduced Precision@n game (n * C(m, n) actions), the
  paper's minimax-optimal Theta(T^{1/2}) algorithm for P@n with top-1 feedback.
  Registry name ``zt_nw2``; pass ``n`` (the P@n cut-off, default min(5, m)).
* ``CascadeLinUCBRanker`` / ``CascadeLinTSRanker`` (Zong et al., UAI 2016):
  Algorithms 1-3 of the paper with ``M_0 = I``; all k displayed items are
  examined, so all k (x, relevance) pairs enter M and B.
* ``LinearEpsGreedyRanker``: ridge regression on the revealed (x, relevance)
  pairs, with epsilon-random k-sets on top.
* ``DBGDRanker`` (Yue & Joachims, ICML 2009): candidate w + delta u, compared
  by team-draft interleaving (Radlinski et al., CIKM 2008). Clicks come from a
  cascading click model applied to the revealed top-k relevances only.
* ``PDGDRanker`` (Oosterhuis & de Rijke, CIKM 2018): Plackett-Luce sampling,
  preferences "clicked > unclicked, for documents above the last click plus
  the one after it", capped at position k, and debiased with rho.

Items below position k never generate feedback. The non-contextual UCB/greedy
arms order them by empirical mean, since exploring there cannot pay off.
"""

import logging
from dataclasses import dataclass
from itertools import combinations
from math import erf, pi, sqrt
from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np

from ecommerce_ner.online_ltr import (
    MIN_FEEDBACK,
    ContextualTopKRanker,
    FullInfoFTPLRanker,
    FullInfoListNetRanker,
    RandomRanker,
    TopKFeedbackRanker,
)

logger = logging.getLogger(__name__)

Schedule = Union[float, Callable[[int], float]]


def _schedule(value: Schedule, t: int) -> float:
    return float(value(t)) if callable(value) else float(value)


def _order(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """argsort descending with uniformly random tie-breaking (inf/-inf allowed)."""
    return np.lexsort((rng.random(len(scores)), -np.asarray(scores, dtype=float)))


def _top_then_tail(top_scores: np.ndarray, tail_scores: np.ndarray, k: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Top-k items by ``top_scores`` (in that order), remaining items by ``tail_scores``."""
    top = _order(top_scores, rng)[:k]
    mask = np.ones(len(top_scores), dtype=bool)
    mask[top] = False
    rest = np.flatnonzero(mask)
    return np.concatenate([top, rest[_order(tail_scores[rest], rng)]])


def _random_top_then_tail(tail_scores: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """A uniformly random ordered k-set on top, the rest by ``tail_scores``."""
    return _top_then_tail(rng.random(len(tail_scores)), tail_scores, k, rng)


class _Pending:
    """rank()/observe() alternation check shared by all arms."""

    _pending = None

    def _push(self, value) -> None:
        if self._pending is not None:
            raise RuntimeError("observe() must be called before the next rank()")
        self._pending = value

    def _pop(self):
        if self._pending is None:
            raise RuntimeError("rank() must be called before observe()")
        value, self._pending = self._pending, None
        return value


# ---------------------------------------------------------------------------
# Non-contextual arms
# ---------------------------------------------------------------------------

class RandomNonContextualRanker(_Pending):
    """Uniformly random permutation of m items; ignores feedback (worst case)."""

    def __init__(self, m: int, k: int = 1, random_state: Optional[int] = None):
        self.m, self.k = m, k
        self.rng = np.random.default_rng(random_state)

    def rank(self) -> np.ndarray:
        sigma = self.rng.permutation(self.m)
        self._push(sigma)
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        self._pop()


class _ItemStatsRanker(_Pending):
    """Per-item counts / reward sums from revealed top-k relevances (scaled to [0, 1])."""

    def __init__(self, m: int, k: int, max_grade: float = 1.0, random_state: Optional[int] = None):
        if not 1 <= k <= m:
            raise ValueError(f"k must be in [1, m], got k={k}, m={m}")
        self.m, self.k, self.max_grade = m, k, float(max_grade)
        self.rng = np.random.default_rng(random_state)
        self.n = np.zeros(m)          # times observed (shown in the top k)
        self.s = np.zeros(m)          # sum of scaled relevances
        self.t = 0

    @property
    def mean(self) -> np.ndarray:
        return np.divide(self.s, self.n, out=np.zeros(self.m), where=self.n > 0)

    def index(self) -> np.ndarray:
        raise NotImplementedError

    def rank(self) -> np.ndarray:
        self.t += 1
        sigma = _top_then_tail(self.index(), self.mean, self.k, self.rng)
        self._push(sigma)
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        sigma = self._pop()
        rel = np.asarray(top_k_relevances, dtype=float)[: self.k]
        items = sigma[: len(rel)]
        self.n[items] += 1.0
        self.s[items] += np.clip(rel / self.max_grade, 0.0, 1.0)


class EpsilonGreedyRanker(_ItemStatsRanker):
    """epsilon-greedy with top-k feedback: explore a random k-set w.p. epsilon, else sort by mean."""

    def __init__(self, m: int, k: int, epsilon: Schedule = 0.1, max_grade: float = 1.0,
                 random_state: Optional[int] = None):
        super().__init__(m, k, max_grade, random_state)
        self.epsilon = epsilon

    def rank(self) -> np.ndarray:
        self.t += 1
        if self.rng.random() < _schedule(self.epsilon, self.t):
            sigma = _random_top_then_tail(self.mean, self.k, self.rng)
        else:
            sigma = _order(self.mean, self.rng)
        self._push(sigma)
        return sigma


class CascadeUCB1Ranker(_ItemStatsRanker):
    """CascadeUCB1 (Kveton et al. 2015): U_t(e) = w(e) + sqrt(alpha log t / T(e)); unseen items first.

    ``alpha`` = 1.5 is the paper's constant; other values are only for tuning.
    """

    def __init__(self, m: int, k: int, alpha: float = 1.5, max_grade: float = 1.0,
                 random_state: Optional[int] = None):
        super().__init__(m, k, max_grade, random_state)
        self.alpha = alpha

    def index(self) -> np.ndarray:
        bonus = np.sqrt(self.alpha * np.log(max(self.t, 1)) / np.maximum(self.n, 1))
        return np.where(self.n > 0, self.mean + bonus, np.inf)


def _bernoulli_kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    eps = 1e-12
    p = np.clip(p, eps, 1 - eps)
    q = np.clip(q, eps, 1 - eps)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def kl_ucb_index(mean: np.ndarray, n: np.ndarray, level: float, iters: int = 20) -> np.ndarray:
    """max{q in [mean, 1] : n KL(mean, q) <= level}, by vectorised bisection (error < 2^-iters)."""
    eps = 1e-12
    p = np.clip(mean, eps, 1 - eps)
    # KL(p, q) = neg_entropy(p) - p log q - (1 - p) log(1 - q)
    target = level / np.maximum(n, 1) - (p * np.log(p) + (1 - p) * np.log(1 - p))
    lo, hi = np.array(mean, dtype=float), np.ones_like(p)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        q = np.minimum(mid, 1 - eps)
        ok = -p * np.log(q) - (1 - p) * np.log1p(-q) <= target
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return lo


class CascadeKLUCBRanker(_ItemStatsRanker):
    """CascadeKL-UCB (Kveton et al. 2015), exploration level log t + 3 log log t.

    ``log log t`` is clamped at 0 for t < e^e, where it is undefined or negative.
    Tuning knobs (defaults = the paper): level = level_scale * log t + c log log t.
    """

    def __init__(self, m: int, k: int, c: float = 3.0, level_scale: float = 1.0,
                 max_grade: float = 1.0, random_state: Optional[int] = None):
        super().__init__(m, k, max_grade, random_state)
        self.c, self.level_scale = c, level_scale

    def index(self) -> np.ndarray:
        log_t = np.log(max(self.t, 1))
        level = self.level_scale * log_t + self.c * np.log(max(log_t, 1.0))
        return np.where(self.n > 0, kl_ucb_index(self.mean, self.n, level), np.inf)


class PBMUCBRanker(_ItemStatsRanker):
    """PBM-UCB (Lagree et al. 2016) with kappa = 1 on the k observed positions, 0 below.

    U_k = S/tilde N + sqrt(N / tilde N) sqrt(delta / (2 tilde N)), delta = (1 + eps) log t.
    ``delta_scale`` (default 1, the paper) multiplies delta, for tuning only.
    """

    def __init__(self, m: int, k: int, eps: float = 0.01, delta_scale: float = 1.0,
                 max_grade: float = 1.0, random_state: Optional[int] = None):
        super().__init__(m, k, max_grade, random_state)
        self.eps, self.delta_scale = eps, delta_scale

    def index(self) -> np.ndarray:
        delta = self.delta_scale * (1.0 + self.eps) * np.log(max(self.t, 1))
        n_tilde = np.maximum(self.n, 1)  # = N, since kappa_l = 1 wherever feedback exists
        bonus = np.sqrt(self.n / n_tilde) * np.sqrt(delta / (2.0 * n_tilde))
        return np.where(self.n > 0, self.mean + bonus, np.inf)


class TopRankRanker(_Pending):
    """TopRank (Lattimore et al. 2018, Algorithm 1) with display length k.

    Keeps a relation G ((j, i) in G means "i beats j"), peels it into blocks
    P_1, P_2, ... of minimal elements, shuffles each block, and adds (j, i) once
    S_ij >= sqrt(2 N_ij log(c sqrt(N_ij) / delta)), where
    S_ij = sum of (C_i - C_j) over rounds with i and j in the same block and
    c = 4 sqrt(2/pi) / erf(sqrt 2). delta defaults to 1/horizon (their Theorem 1);
    ``delta_scale`` (tuning only) gives delta = min(0.5, delta_scale / horizon).
    """

    def __init__(self, m: int, k: int, horizon: int, delta: Optional[float] = None,
                 delta_scale: float = 1.0, max_grade: float = 1.0,
                 random_state: Optional[int] = None):
        if not 1 <= k <= m:
            raise ValueError(f"k must be in [1, m], got k={k}, m={m}")
        self.m, self.k, self.max_grade = m, k, float(max_grade)
        self.delta = delta if delta is not None else min(0.5, delta_scale / horizon)
        self.c = 4.0 * sqrt(2.0 / pi) / erf(sqrt(2.0))
        self.rng = np.random.default_rng(random_state)
        self.S = np.zeros((m, m))
        self.N = np.zeros((m, m))
        self.G = np.zeros((m, m), dtype=bool)   # G[j, i]: (j, i) in G, i.e. alpha(j) < alpha(i)
        self._blocks: Optional[list] = None
        self.n_cycles = 0

    def blocks(self) -> list:
        """Partition into blocks by repeatedly taking min_G of the remaining items."""
        if self._blocks is None:
            remaining = np.arange(self.m)
            blocks = []
            while len(remaining):
                sub = self.G[np.ix_(remaining, remaining)]
                is_min = ~sub.any(axis=1)
                if not is_min.any():          # cycle in G (low probability, Remark 2): lump the rest
                    self.n_cycles += 1
                    is_min[:] = True
                blocks.append(remaining[is_min])
                remaining = remaining[~is_min]
            self._blocks = blocks
        return self._blocks

    def rank(self) -> np.ndarray:
        blocks = self.blocks()
        sigma = np.concatenate([self.rng.permutation(b) for b in blocks])
        self._push((sigma, blocks))
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        sigma, blocks = self._pop()
        rel = np.asarray(top_k_relevances, dtype=float)[: self.k]
        clicks = np.zeros(self.m)
        clicks[sigma[: len(rel)]] = np.clip(rel / self.max_grade, 0.0, 1.0)
        shown = set(sigma[: len(rel)].tolist())
        changed = False
        for b in blocks:
            if len(b) < 2 or not shown.intersection(b.tolist()):
                continue   # blocks entirely below position k: all C = 0, U = 0
            ix = np.ix_(b, b)
            U = clicks[b][:, None] - clicks[b][None, :]
            self.S[ix] += U
            self.N[ix] += np.abs(U)
            N = self.N[ix]
            with np.errstate(divide="ignore", invalid="ignore"):
                thr = np.sqrt(2.0 * N * np.log(self.c * np.sqrt(N) / self.delta))
            new = (self.S[ix] >= thr) & (N > 0)          # new[a, b]: item b[a] beats item b[b']
            if new.any():
                rows, cols = np.nonzero(new)
                self.G[b[cols], b[rows]] = True          # add (j, i) with i = b[rows], j = b[cols]
                changed = True
        if changed:
            self._blocks = None


class RankedBanditsRanker(_Pending):
    """Ranked Bandits Algorithm (Radlinski et al. 2008) with one Exp3 per slot 1..k.

    Exp3 (Auer et al. 2002): p = (1 - gamma) w / sum(w) + gamma / m, reward
    estimate x / p on the pulled arm, log w += gamma x_hat / m. gamma defaults to
    Auer et al.'s min(1, sqrt(m ln m / ((e - 1) T))), times ``gamma_scale`` (1; for
    tuning) and capped at 1. A slot whose pick is
    already taken above gets an arbitrary (random) unused item and reward 0.
    Slots below k are filled by empirical mean.
    """

    def __init__(self, m: int, k: int, horizon: int, gamma: Optional[float] = None,
                 gamma_scale: float = 1.0, reward: str = "first_click", max_grade: float = 1.0,
                 random_state: Optional[int] = None):
        if not 1 <= k <= m:
            raise ValueError(f"k must be in [1, m], got k={k}, m={m}")
        if reward not in ("first_click", "relevance"):
            raise ValueError(f"Unknown reward {reward!r}")
        self.m, self.k, self.max_grade, self.reward = m, k, float(max_grade), reward
        self.gamma = gamma if gamma is not None else min(
            1.0, gamma_scale * sqrt(m * np.log(m) / ((np.e - 1) * horizon)))
        self.rng = np.random.default_rng(random_state)
        self.log_w = np.zeros((k, m))
        self.n = np.zeros(m)
        self.s = np.zeros(m)

    def _probs(self, i: int) -> np.ndarray:
        w = np.exp(self.log_w[i] - self.log_w[i].max())
        return (1.0 - self.gamma) * w / w.sum() + self.gamma / self.m

    def rank(self) -> np.ndarray:
        used = np.zeros(self.m, dtype=bool)
        picks, probs, own = [], [], []
        top = []
        for i in range(self.k):
            p = self._probs(i)
            b_hat = int(min(np.searchsorted(np.cumsum(p), self.rng.random() * p.sum()), self.m - 1))
            if used[b_hat]:
                b = int(self.rng.choice(np.flatnonzero(~used)))
            else:
                b = b_hat
            used[b] = True
            top.append(b)
            picks.append(b_hat)
            probs.append(p[b_hat])
            own.append(b == b_hat)
        rest = np.flatnonzero(~used)
        mean = np.divide(self.s, self.n, out=np.zeros(self.m), where=self.n > 0)
        sigma = np.concatenate([np.array(top), rest[_order(mean[rest], self.rng)]])
        self._push((sigma, picks, probs, own))
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        sigma, picks, probs, own = self._pop()
        rel = np.clip(np.asarray(top_k_relevances, dtype=float)[: self.k] / self.max_grade, 0.0, 1.0)
        self.n[sigma[: len(rel)]] += 1.0
        self.s[sigma[: len(rel)]] += rel
        if self.reward == "first_click":
            hits = np.flatnonzero(rel > 0)
            f = np.zeros(len(rel))
            if len(hits):
                f[hits[0]] = 1.0     # the simulated user clicks the first relevant item only
        else:
            f = rel
        for i in range(len(rel)):
            x = f[i] if own[i] else 0.0
            if x:
                self.log_w[i, picks[i]] += self.gamma * (x / probs[i]) / self.m


# ---------------------------------------------------------------------------
# Zhang & Tewari (2023): NeighborhoodWatch2 for Precision@n
# ---------------------------------------------------------------------------

def _colex_rank(sets: np.ndarray, binom: np.ndarray) -> np.ndarray:
    """Colexicographic rank of each sorted row of ``sets``: sum_i C(c_i, i + 1)."""
    return binom[sets, np.arange(1, sets.shape[1] + 1)].sum(axis=1)


class NeighborhoodWatchPrecisionRanker(_Pending):
    """Zhang & Tewari (2023), Algorithm 1: NEIGHBORHOODWATCH2 on the reduced P@n game.

    "On the Minimax Regret in Online Ranking with Top-k Feedback", arXiv:2309.02425v2.
    The paper's only algorithm. It targets Precision@n with binary relevance,
    where the game is locally observable for every k (Theorem 12), so the minimax
    regret is Theta(T^{1/2}). For SumLoss / PairwiseLoss / DCG the paper proves
    Theta(T^{2/3}) for k <= m - 2 (Theorem 6, Cors. 7-8) and names Chaudhuri &
    Tewari's Algorithm 1 (``alg1``) as the matching algorithm, so there is no
    separate arm for those. The setting is non-contextual only.

    Reduced action set (Sec. 8). P@n depends only on the top-n set, and with top-1
    feedback only the item on top is observed, so an action is c = (S, z): an
    n-set S and its top item z in S. |C| = n C(m, n). One representative per
    set forms A (we take z = min S; the paper allows any choice), and D = C \\ A.
    Neighbours (Lemma 10) are the sets that differ by one swap, so
    |N_k ∩ A| = 1 + n(m - n).

    Algorithm 1 (lines 3-11), per round t:
        Q_tka = 1_A(k) 1_{N_k∩A}(a) exp(-eta sum_s Z~_ska) / sum_{b∈N_k∩A} exp(-eta sum_s Z~_skb)
                + 1_D(k) 1_A(a) / |A|                                         (line 4)
        P~_t = stationary distribution of Q_t                                 (line 5)
        P_t = (1 - gamma) P~_t + gamma / |C|; A_t ~ P_t                       (lines 6-7)
        Ẑ_tka = P~_tk v^{ak}(A_t, Phi_t) / P_{t,A_t}                           (line 9)
        beta_tka = eta V^2 sum_{b ∈ N^+_{ak}} P~_tk^2 / P_tb                     (line 10)
        Z~_tka = Ẑ_tka - beta_tka                                              (line 11)
    The D rows of Q put no mass on D, so P~ is zero on D and is the stationary
    distribution of the A x A block (computed by warm-started power iteration).
    Duplicates d ∈ D are played only through the gamma/|C| exploration. That is
    exactly the information the estimator needs: (S, z) reveals R(z).

    v^{ab} (Definition 8, Lemma 13). For neighbours a = S ∪ {y} \\ {x}, k = S:
    l_a - l_k = R(x) - R(y) for negated P@n. Following the row combination in the
    proof of Theorem 12 (Table 4, [0 1 -1 0] = 2[1100] + [0011] - 2[1010] - [0101]):
        v^{ak}((set_a, top y), phi) = 2 - phi,  v^{ak}((set_k, top x), phi) = -(2 - phi),
    and 0 on every other action. So V = max ||v||_inf = 2 (Lemma 13's bound is 4).
    v^{kk} = 0 and N_{kk} = ∅ (Lattimore & Szepesvári 2019a), so Z~_tkk = 0.

    Parameters (Theorem 14): eta = sqrt(log K / T) / V and gamma = eta K V with
    K = |C|. gamma >= 1 (uniform play) unless T > K^2 log K: at m = 20, n = 5 the
    theory gamma is about 60 and is clipped to 1. Pass ``eta`` / ``gamma`` to
    override (``eta_scale`` multiplies the theory eta).

    What the guarantee covers at a finite horizon (checked against the paper and against
    Lattimore & Szepesvári, arXiv:1805.09247v2, "LS" below; lines 3-11 above match Z&T's
    Algorithm 1 term by term, see tests/test_level1_extra.py):
      * Theorem 14 proves O((KV/eps_G) sqrt(T log K)) via LS Theorem 2. LS App. B, Step 1
        needs eta |Ẑ_tka| <= eta V K / gamma = 1 and eta beta_tka <= eta K V <= 1
        (assumptions (a), (b) of LS Theorem 6), i.e. gamma = eta K V <= 1, i.e.
        T >= K^2 log K. LS state that their bound is trivial for n < K^2 log(K / delta).
        Below that horizon the theory gamma is clipped to 1 and P_t (line 6) is uniform on C.
        At m = 6, n = 2 (K = 30) the threshold is T ~ 3060.
      * A small fixed gamma with eta >> eta_theory (e.g. gamma = 0.05, 10 eta) breaks (a):
        eta V K / gamma ~ 200. One draw of a duplicate (probability gamma / K) then moves
        sum_s Z~ by about 200 / eta. beta_tka grows like eta / gamma. Both swamp the signal
        P~_k (l_a - l_k), and P~ stays near uniform. This is a property of the
        parameters, not an implementation error.
      * At the theory gamma, beta_tka ~ eta V^2 P~_k^2 (n - 1) K / gamma = (n - 1) V P~_k^2
        per round does not shrink with T. At reachable horizons it, not the loss
        signal, sets Q_t: the best set's P~ levels off near 0.5 (m = 6, n = 2, T up to 1e5).
        beta exists only for LS's high-probability bound. LS Remark 2: beta = 0 gives
        the expected-regret bound, and Theorem 14 is a bound on E[R_T]. Set
        ``bias_correction=False`` for that variant; it concentrates P~ on the best set
        at the same horizons.
      * Footnote 7 drops LS's REDISTRIBUTE because P@n has no degenerate actions. LS's
        Lemma 4(e) (P_td >= P~_tk / 4K for every duplicate d of k) comes from
        REDISTRIBUTE, and the LS App. B Step 2 bound on sum_a Q_tka beta_tka uses it.
        P@n's D consists entirely of duplicates (Z&T Remark 4). We follow Z&T and leave
        REDISTRIBUTE out. Adding it (each duplicate gets P~_s / 2K) did not change the
        plateau above in our checks.

    Adaptations, all outside the P@n game: the top-k feedback beyond the first
    value is not used by the algorithm (the paper: top-1 suffices, Sec. 8);
    relevance is binarised as phi = 1[R > 0], matching the P@n measure. Positions
    2..n (the rest of S) and n+1..m are free in the P@n game; they are filled by
    empirical mean relevance from all revealed values, so DCG is not wasted.
    """

    def __init__(self, m: int, k: int, horizon: int, n: Optional[int] = None,
                 eta: Optional[float] = None, gamma: Optional[float] = None, eta_scale: float = 1.0,
                 V: Optional[float] = None, bias_correction: bool = True, max_grade: float = 1.0,
                 tol: float = 1e-10, max_iter: int = 20000, random_state: Optional[int] = None):
        from math import comb
        from scipy import sparse

        n = min(5, m) if n is None else int(n)
        if not 1 <= n <= m:
            raise ValueError(f"n must be in [1, m], got n={n}, m={m}")
        if not 1 <= k <= m:
            raise ValueError(f"k must be in [1, m], got k={k}, m={m}")
        self.m, self.k, self.n, self.horizon = m, k, n, horizon
        self.max_grade = float(max_grade)
        self.rng = np.random.default_rng(random_state)
        self.tol, self.max_iter = tol, max_iter
        self.bias_correction = bias_correction

        # --- reduced action set: A = n-subsets (rep top = min item), C = A x {top in S} ---
        binom = np.array([[comb(x, i) for i in range(n + 2)] for x in range(m + 1)], dtype=np.int64)
        self.sets = np.array(list(combinations(range(m), n)), dtype=np.int64).reshape(-1, n)
        n_sets = len(self.sets)
        colex_to_idx = np.empty(n_sets, dtype=np.int64)
        colex_to_idx[_colex_rank(self.sets, binom)] = np.arange(n_sets)
        in_set = np.zeros((n_sets, m), dtype=bool)
        in_set[np.arange(n_sets)[:, None], self.sets] = True
        self.comp = np.nonzero(~in_set)[1].reshape(n_sets, m - n)       # sorted complements
        self.n_out = m - n
        J = n * (m - n)
        self.nbr = np.empty((n_sets, J), dtype=np.int64)                # a = nbr[k, i*(m-n)+y]
        self.out_item = np.repeat(self.sets, m - n, axis=1)              # x leaves k ...
        self.in_item = np.tile(self.comp, (1, n))                       # ... y enters
        for i in range(n):
            for yi in range(m - n):
                new = self.sets.copy()
                new[:, i] = self.comp[:, yi]
                new.sort(axis=1)
                self.nbr[:, i * (m - n) + yi] = colex_to_idx[_colex_rank(new, binom)]
        # rev[k, j]: index of k inside row nbr[k, j] (swap y out, x back in).
        self.rev = np.empty_like(self.nbr)
        for i in range(n):
            blk = slice(i * (m - n), (i + 1) * (m - n))
            a = self.nbr[:, blk]
            pos_y = (self.sets[a] < self.in_item[:, blk, None]).sum(axis=2)
            pos_x = (self.comp[a] < self.out_item[:, blk, None]).sum(axis=2)
            self.rev[:, blk] = pos_y * (m - n) + pos_x

        self.n_sets = n_sets                         # |A|
        self.n_actions = n * n_sets                  # K = |C|
        self.V = 2.0 if V is None else float(V)
        K = self.n_actions
        self.eta_theory = np.sqrt(np.log(K) / horizon) / self.V if K > 1 else 0.0
        self.gamma_theory = min(1.0, self.eta_theory * K * self.V) if K > 1 else 1.0
        self.eta = float(eta) if eta is not None else eta_scale * self.eta_theory
        self.gamma = float(gamma) if gamma is not None else min(1.0, self.eta * K * self.V)
        if K == 1:
            self.gamma = 1.0
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")

        self.cum_z = np.zeros((n_sets, J))           # sum_s Z~_ska over neighbours (self column is 0)
        self.p_tilde = np.full(n_sets, 1.0 / n_sets)
        # Q^T in CSR with a fixed sparsity pattern; _qt_perm maps Q's row-major data into it.
        cols = np.concatenate([np.arange(n_sets)[:, None], self.nbr], axis=1)
        Q = sparse.csr_matrix((np.arange(cols.size, dtype=float), cols.ravel(),
                               np.arange(0, cols.size + 1, J + 1)), shape=(n_sets, n_sets))
        self._QT = Q.T.tocsr()
        self._qt_perm = self._QT.data.astype(np.int64)
        self.cnt = np.zeros(m)
        self.sum = np.zeros(m)
        self.t = 0
        self.n_power_iters = 0

    # -- Algorithm 1, lines 4-6 ------------------------------------------------
    def q_matrix(self) -> np.ndarray:
        """Rows of Q_t on N_k ∩ A, as an (|A|, 1 + n(m-n)) array (column 0 is k itself)."""
        logits = np.empty((self.n_sets, self.cum_z.shape[1] + 1))
        logits[:, 0] = 0.0
        np.multiply(self.cum_z, -self.eta, out=logits[:, 1:])
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(axis=1, keepdims=True)
        return logits

    def stationary(self, q: np.ndarray, p0: Optional[np.ndarray] = None) -> np.ndarray:
        """P~ with P~^T = P~^T Q, warm-started from ``p0`` (default: the previous P~).

        Solves (I - Q^T + 1 1^T / |A|) p = 1 / |A| by GMRES (unique when Q is
        irreducible; Q has self-loops and a connected neighbour graph). Falls back to
        power iteration if GMRES does not reach ``tol``.
        """
        from scipy.sparse.linalg import LinearOperator, gmres

        self._QT.data[:] = q.ravel()[self._qt_perm]
        QT, N = self._QT, self.n_sets
        p = (self.p_tilde if p0 is None else p0).copy()
        if N == 1:
            return np.ones(1)

        def matvec(x):
            self.n_power_iters += 1
            return x - QT @ x + x.sum() / N

        x, info = gmres(LinearOperator((N, N), matvec=matvec, dtype=float), np.full(N, 1.0 / N),
                        x0=p, rtol=self.tol, atol=0.0, restart=50, maxiter=20)
        x = np.clip(x, 0.0, None)
        if info == 0 and x.sum() > 0:
            x /= x.sum()
            if np.abs(QT @ x - x).sum() < 10 * self.tol + 1e-12:
                return x
        for _ in range(self.max_iter):
            new = QT @ p
            new /= new.sum()
            self.n_power_iters += 1
            if np.abs(new - p).sum() < self.tol:
                return new
            p = new
        logger.warning("NW2 stationary distribution did not converge in %d iterations", self.max_iter)
        return p

    def action_prob(self, s: int, top: int, p_tilde: Optional[np.ndarray] = None) -> float:
        """P_t((S_s, top)) = (1 - gamma) P~_s 1[top is the representative] + gamma / |C|."""
        p_tilde = self.p_tilde if p_tilde is None else p_tilde
        rep = top == self.sets[s, 0]
        return (1.0 - self.gamma) * p_tilde[s] * rep + self.gamma / self.n_actions

    # -- Algorithm 1, lines 9-11 -----------------------------------------------
    def v(self, k: int, j: int, s: int, top: int, phi: float) -> float:
        """v^{ak}((S_s, top), phi) with a = nbr[k, j] (Table 4 combination; see class docstring)."""
        a = self.nbr[k, j]
        if s == a and top == self.in_item[k, j]:
            return 2.0 - phi
        if s == k and top == self.out_item[k, j]:
            return -(2.0 - phi)
        return 0.0

    def z_hat_entries(self, s: int, top: int, phi: float, p_at: float,
                      p_tilde: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Non-zero entries (rows k, cols j, values) of Ẑ_t after playing (S_s, top) and seeing phi.

        v^{ak}(A_t, .) is non-zero only if A_t = (set_k, top x) (k = s, x = top swapped out),
        or A_t = (set_a, top y) (a = s, y = top swapped in): 2(m - n) entries.
        """
        p_tilde = self.p_tilde if p_tilde is None else p_tilde
        i = int(np.searchsorted(self.sets[s], top))
        js = i * self.n_out + np.arange(self.n_out)
        w = (2.0 - phi) / p_at
        ks = self.nbr[s, js]
        rows = np.concatenate([np.full(self.n_out, s), ks])
        cols = np.concatenate([js, self.rev[s, js]])
        vals = np.concatenate([-p_tilde[s] * w * np.ones(self.n_out), p_tilde[ks] * w])
        return rows, cols, vals

    def beta(self, p_tilde: Optional[np.ndarray] = None) -> np.ndarray:
        """beta_tka = eta V^2 P~_k^2 (h_a + h_k), h_c = sum over the n actions of set c of 1 / P_tb."""
        p_tilde = self.p_tilde if p_tilde is None else p_tilde
        K = self.n_actions
        h = 1.0 / ((1.0 - self.gamma) * p_tilde + self.gamma / K) + (self.n - 1) * K / self.gamma
        return self.eta * self.V ** 2 * (p_tilde ** 2)[:, None] * (h[self.nbr] + h[:, None])

    # -- protocol ----------------------------------------------------------------
    def rank(self) -> np.ndarray:
        self.t += 1
        self.p_tilde = self.stationary(self.q_matrix())
        if self.rng.random() < self.gamma:
            s = int(self.rng.integers(self.n_sets))
            top = int(self.sets[s, self.rng.integers(self.n)])
        else:
            s = int(self.rng.choice(self.n_sets, p=self.p_tilde))
            top = int(self.sets[s, 0])
        p_at = self.action_prob(s, top)
        mean = np.divide(self.sum, self.cnt, out=np.zeros(self.m), where=self.cnt > 0)
        rest = self.sets[s][self.sets[s] != top]
        rest = rest[_order(mean[rest], self.rng)]
        comp = self.comp[s][_order(mean[self.comp[s]], self.rng)]
        sigma = np.concatenate([[top], rest, comp]).astype(np.int64)
        self._push((s, top, p_at, sigma))
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        s, top, p_at, sigma = self._pop()
        rel = np.asarray(top_k_relevances, dtype=float)[: self.k]
        if len(rel) == 0:
            return
        phi = float(rel[0] > 0)
        rows, cols, vals = self.z_hat_entries(s, top, phi, p_at)
        if self.bias_correction:
            self.cum_z -= self.beta()
        np.add.at(self.cum_z, (rows, cols), vals)
        # Side statistics, used only to order the positions the P@n game leaves free.
        self.cnt[sigma[: len(rel)]] += 1.0
        self.sum[sigma[: len(rel)]] += np.clip(rel / self.max_grade, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Contextual arms
# ---------------------------------------------------------------------------

class _RidgeStats:
    """M = I + sigma^-2 sum x x^T (kept as M^-1 via Sherman-Morrison), B = sum x y."""

    def __init__(self, d: int, noise_sd: float = 1.0):
        self.Minv = np.eye(d)
        self.B = np.zeros(d)
        self.var = noise_sd ** 2

    @property
    def theta(self) -> np.ndarray:
        return self.Minv @ self.B / self.var

    def update(self, X: np.ndarray, y: np.ndarray) -> None:
        for x, r in zip(X, y):
            Mx = self.Minv @ x
            self.Minv -= np.outer(Mx, Mx) / (self.var + x @ Mx)
            self.B += x * r


class CascadeLinUCBRanker(_Pending):
    """CascadeLinUCB (Zong et al. 2016, Alg. 2): U(e) = min(x^T theta + c sqrt(x^T M^-1 x), 1).

    ``c`` defaults to 1.0. Theorem 1's value, sqrt(d log(1 + nK/(d sigma^2)) + 2 log(nK)) + ||theta*||,
    is about 10 here and explores very conservatively.
    """

    def __init__(self, d: int, k: int, c: float = 1.0, noise_sd: float = 1.0,
                 max_grade: float = 1.0, random_state: Optional[int] = None):
        self.d, self.k, self.c, self.max_grade = d, k, c, float(max_grade)
        self.stats = _RidgeStats(d, noise_sd)
        self.rng = np.random.default_rng(random_state)

    def _top_scores(self, X: np.ndarray, theta: np.ndarray) -> np.ndarray:
        width = np.sqrt(np.einsum("ij,jk,ik->i", X, self.stats.Minv, X).clip(min=0.0))
        return np.minimum(X @ theta + self.c * width, 1.0)

    def rank(self, X: np.ndarray) -> np.ndarray:
        theta = self.stats.theta
        sigma = _top_then_tail(self._top_scores(X, theta), X @ theta, min(self.k, len(X)), self.rng)
        self._push((X, sigma))
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        X, sigma = self._pop()
        rel = np.asarray(top_k_relevances, dtype=float)[: self.k]
        self.stats.update(X[sigma[: len(rel)]], np.clip(rel / self.max_grade, 0.0, 1.0))


class CascadeLinTSRanker(CascadeLinUCBRanker):
    """CascadeLinTS (Zong et al. 2016, Alg. 1): theta_t ~ N(theta_bar, M^-1), rank by x^T theta_t."""

    def __init__(self, d: int, k: int, noise_sd: float = 1.0, max_grade: float = 1.0,
                 random_state: Optional[int] = None):
        super().__init__(d, k, c=0.0, noise_sd=noise_sd, max_grade=max_grade, random_state=random_state)

    def rank(self, X: np.ndarray) -> np.ndarray:
        theta_bar = self.stats.theta
        cov = 0.5 * (self.stats.Minv + self.stats.Minv.T)
        theta = self.rng.multivariate_normal(theta_bar, cov, method="cholesky")
        sigma = _top_then_tail(X @ theta, X @ theta_bar, min(self.k, len(X)), self.rng)
        self._push((X, sigma))
        return sigma


class LinearEpsGreedyRanker(CascadeLinUCBRanker):
    """Linear epsilon-greedy: ridge estimate from revealed top-k pairs; random k-set on top w.p. epsilon."""

    def __init__(self, d: int, k: int, epsilon: Schedule = 0.1, max_grade: float = 1.0,
                 random_state: Optional[int] = None):
        super().__init__(d, k, c=0.0, max_grade=max_grade, random_state=random_state)
        self.epsilon = epsilon
        self.t = 0

    def rank(self, X: np.ndarray) -> np.ndarray:
        self.t += 1
        mean = X @ self.stats.theta
        if self.rng.random() < _schedule(self.epsilon, self.t):
            sigma = _random_top_then_tail(mean, min(self.k, len(X)), self.rng)
        else:
            sigma = _order(mean, self.rng)
        self._push((X, sigma))
        return sigma


# ---------------------------------------------------------------------------
# Click simulation (DBGD / PDGD) from the revealed top-k only
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClickModel:
    """Cascading click model (Oosterhuis & de Rijke 2018, Table 2; 5-grade scale).

    Probabilities are given on grades 0..4 and linearly interpolated on the
    normalised grade r / max_grade, so binary relevance uses the 0 and 4
    columns and 3-grade LETOR relevance uses columns 0, 2 and 4.
    """

    click_prob: Tuple[float, ...]
    stop_prob: Tuple[float, ...]

    def _interp(self, table: Tuple[float, ...], rel: np.ndarray, max_grade: float) -> np.ndarray:
        return np.interp(np.asarray(rel, dtype=float) / max_grade, np.linspace(0, 1, len(table)), table)

    def sample(self, top_k_relevances: Sequence[float], max_grade: float,
               rng: np.random.Generator) -> np.ndarray:
        """Boolean clicks over the revealed positions; the user scans top-down and may stop."""
        rel = np.asarray(top_k_relevances, dtype=float)
        pc = self._interp(self.click_prob, rel, max_grade)
        ps = self._interp(self.stop_prob, rel, max_grade)
        clicks = np.zeros(len(rel), dtype=bool)
        for i in range(len(rel)):
            if rng.random() < pc[i]:
                clicks[i] = True
                if rng.random() < ps[i]:
                    break
        return clicks


CLICK_MODELS = {
    "perfect": ClickModel((0.0, 0.2, 0.4, 0.8, 1.0), (0.0, 0.0, 0.0, 0.0, 0.0)),
    "navigational": ClickModel((0.05, 0.3, 0.5, 0.7, 0.95), (0.2, 0.3, 0.5, 0.7, 0.9)),
    "informational": ClickModel((0.4, 0.6, 0.7, 0.8, 0.9), (0.1, 0.2, 0.3, 0.4, 0.5)),
}


def _click_model(model: Union[str, ClickModel]) -> ClickModel:
    return CLICK_MODELS[model] if isinstance(model, str) else model


def team_draft_interleave(list_a: np.ndarray, list_b: np.ndarray,
                          rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Team-draft interleaving (Radlinski, Kurup & Joachims 2008).

    Returns the interleaved permutation and the team (0 = A, 1 = B) of each position.
    """
    m = len(list_a)
    placed = np.zeros(m, dtype=bool)
    out, team = [], []
    ia = ib = 0
    size_a = size_b = 0
    while len(out) < m:
        pick_a = size_a < size_b or (size_a == size_b and rng.random() < 0.5)
        if pick_a:
            while placed[list_a[ia]]:
                ia += 1
            doc, size_a = list_a[ia], size_a + 1
        else:
            while placed[list_b[ib]]:
                ib += 1
            doc, size_b = list_b[ib], size_b + 1
        placed[doc] = True
        out.append(doc)
        team.append(0 if pick_a else 1)
    return np.array(out), np.array(team)


class DBGDRanker(_Pending):
    """Dueling Bandit Gradient Descent (Yue & Joachims 2009), team-draft interleaved comparisons.

    Per round: u ~ Uniform(unit sphere), candidate w' = w + delta u; if w' wins the
    interleaved comparison (more clicks on its team), w <- P(w + step u).
    Defaults delta = 1, step = 0.01 (as in the PDGD paper's DBGD baseline).
    """

    def __init__(self, d: int, k: int, delta: float = 1.0, step: float = 0.01,
                 click_model: Union[str, ClickModel] = "perfect", radius: float = np.inf,
                 max_grade: float = 1.0, random_state: Optional[int] = None):
        self.d, self.k, self.delta, self.step = d, k, delta, step
        self.click_model = _click_model(click_model)
        self.radius, self.max_grade = radius, float(max_grade)
        self.w = np.zeros(d)
        self.rng = np.random.default_rng(random_state)
        self.n_wins = 0

    def rank(self, X: np.ndarray) -> np.ndarray:
        u = self.rng.normal(size=self.d)
        u /= np.linalg.norm(u)
        list_a = _order(X @ self.w, self.rng)
        list_b = _order(X @ (self.w + self.delta * u), self.rng)
        sigma, team = team_draft_interleave(list_a, list_b, self.rng)
        self._push((u, team))
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        u, team = self._pop()
        rel = np.asarray(top_k_relevances, dtype=float)[: self.k]
        clicks = self.click_model.sample(rel, self.max_grade, self.rng)
        wins_b = int(np.sum(clicks & (team[: len(rel)] == 1)))
        wins_a = int(np.sum(clicks & (team[: len(rel)] == 0)))
        if wins_b > wins_a:
            w = self.w + self.step * u
            norm = np.linalg.norm(w)
            self.w = w if norm <= self.radius else w * (self.radius / norm)
            self.n_wins += 1


class PDGDRanker(_Pending):
    """Pairwise Differentiable Gradient Descent (Oosterhuis & de Rijke 2018), linear scorer.

    Rankings are Plackett-Luce samples of f(d) = w.x (Gumbel-max). Inferred
    preferences: clicked d_k > unclicked d_l for every d_l ranked above the last
    click or directly after it, within the revealed top k. Gradient:
    sum rho(k,l) e^{f_k} e^{f_l} / (e^{f_k} + e^{f_l})^2 (x_k - x_l), with
    rho = P(R*|D) / (P(R|D) + P(R*|D)), R* = R with d_k and d_l swapped.
    Defaults: lr = 0.1, zero initialisation (paper's linear model).
    """

    def __init__(self, d: int, k: int, lr: float = 0.1,
                 click_model: Union[str, ClickModel] = "perfect",
                 max_grade: float = 1.0, random_state: Optional[int] = None):
        self.d, self.k, self.lr = d, k, lr
        self.click_model = _click_model(click_model)
        self.max_grade = float(max_grade)
        self.w = np.zeros(d)
        self.rng = np.random.default_rng(random_state)

    def rank(self, X: np.ndarray) -> np.ndarray:
        s = X @ self.w
        sigma = np.argsort(-(s + self.rng.gumbel(size=len(s))), kind="stable")
        self._push((X, s, sigma))
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        X, s, sigma = self._pop()
        rel = np.asarray(top_k_relevances, dtype=float)[: self.k]
        clicks = self.click_model.sample(rel, self.max_grade, self.rng)
        if not clicks.any():
            return
        n_obs = len(rel)
        last = int(np.flatnonzero(clicks)[-1])
        considered = np.arange(min(last + 2, n_obs))
        # PL suffix denominators den_i = sum_{j >= i} e^{s_{sigma_j}} over the full list.
        e = np.exp(s[sigma] - s.max())
        den = np.cumsum(e[::-1])[::-1]
        grad = np.zeros(self.d)
        for a in np.flatnonzero(clicks):
            for b in considered:
                if clicks[b]:
                    continue
                lo, hi = (a, b) if a < b else (b, a)
                # log P(R*) - log P(R): only denominators strictly between lo and hi change.
                seg = den[lo + 1: hi + 1]
                seg_star = seg - e[hi] + e[lo]
                log_ratio = float(np.sum(np.log(seg) - np.log(np.maximum(seg_star, 1e-300))))
                rho = 1.0 / (1.0 + np.exp(-log_ratio))
                dk, dl = sigma[a], sigma[b]
                p = 1.0 / (1.0 + np.exp(-(s[dk] - s[dl])))
                grad += rho * p * (1.0 - p) * (X[dk] - X[dl])
        self.w = self.w + self.lr * grad


# ---------------------------------------------------------------------------
# Registries / factories (used by experiments/level1_benchmark.py)
# ---------------------------------------------------------------------------

NONCONTEXTUAL_ARMS = ("alg1", "ftpl_full", "random", "egreedy", "cascade_ucb1",
                      "cascade_klucb", "pbm_ucb", "toprank", "ranked_exp3", "zt_nw2")
CONTEXTUAL_ARMS = ("alg2_squared", "alg2_kl", "alg2_svm", "alg2_smoothdcg", "listnet_full",
                   "random", "cascade_linucb", "cascade_lints", "lin_egreedy", "dbgd", "pdgd")
FULL_INFO_ARMS = ("ftpl_full", "listnet_full")


def make_noncontextual_arm(name: str, m: int, k: int, horizon: int, max_grade: float = 1.0,
                           random_state: Optional[int] = None, **kwargs):
    """Build a non-contextual arm by registry name (see ``NONCONTEXTUAL_ARMS``)."""
    rs = random_state
    if name == "alg1":
        gain = "dcg" if max_grade > 1 else "identity"
        return TopKFeedbackRanker(m=m, k=k, horizon=horizon, gain=gain, random_state=rs, **kwargs)
    if name == "ftpl_full":
        return FullInfoFTPLRanker(m=m, horizon=horizon, gain="dcg" if max_grade > 1 else "identity",
                                  random_state=rs, **kwargs)
    if name == "random":
        return RandomNonContextualRanker(m, k, random_state=rs)
    simple = {"egreedy": EpsilonGreedyRanker, "cascade_ucb1": CascadeUCB1Ranker,
              "cascade_klucb": CascadeKLUCBRanker, "pbm_ucb": PBMUCBRanker}
    if name in simple:
        return simple[name](m, k, max_grade=max_grade, random_state=rs, **kwargs)
    if name == "toprank":
        return TopRankRanker(m, k, horizon, max_grade=max_grade, random_state=rs, **kwargs)
    if name == "ranked_exp3":
        return RankedBanditsRanker(m, k, horizon, max_grade=max_grade, random_state=rs, **kwargs)
    if name == "zt_nw2":
        return NeighborhoodWatchPrecisionRanker(m, k, horizon, max_grade=max_grade, random_state=rs, **kwargs)
    raise ValueError(f"Unknown non-contextual arm {name!r}; choose from {NONCONTEXTUAL_ARMS}")


def make_contextual_arm(name: str, d: int, k: int, horizon: int, max_grade: float = 1.0,
                        random_state: Optional[int] = None, **kwargs):
    """Build a contextual arm by registry name (see ``CONTEXTUAL_ARMS``).

    Raises ValueError for ``alg2_svm`` with k < 2 (its estimator needs a top-2 pair).
    """
    rs = random_state
    if name.startswith("alg2_"):
        surrogate = name[len("alg2_"):]
        if k < MIN_FEEDBACK.get(surrogate, 1):
            raise ValueError(f"{name} needs top-{MIN_FEEDBACK[surrogate]} feedback, got k={k}")
        return ContextualTopKRanker(d=d, surrogate=surrogate, k=MIN_FEEDBACK[surrogate],
                                    random_state=rs, **kwargs)
    if name == "listnet_full":
        return FullInfoListNetRanker(d=d, **kwargs)
    if name == "random":
        return _ContextualRandom(RandomRanker(random_state=rs))
    table = {"cascade_linucb": CascadeLinUCBRanker, "cascade_lints": CascadeLinTSRanker,
             "lin_egreedy": LinearEpsGreedyRanker, "dbgd": DBGDRanker, "pdgd": PDGDRanker}
    if name in table:
        return table[name](d, k, max_grade=max_grade, random_state=rs, **kwargs)
    raise ValueError(f"Unknown contextual arm {name!r}; choose from {CONTEXTUAL_ARMS}")


class _ContextualRandom(_Pending):
    """Adapter giving ``online_ltr.RandomRanker`` the rank(X)/observe protocol."""

    def __init__(self, ranker):
        self.ranker = ranker

    def rank(self, X: np.ndarray) -> np.ndarray:
        sigma = self.ranker.rank(X)
        self._push(sigma)
        return sigma

    def observe(self, top_k_relevances: Sequence[float]) -> None:
        self._pop()
