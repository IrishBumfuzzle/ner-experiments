"""Tests for online learning to rank with top-k feedback (Chaudhuri & Tewari 2017)."""

import itertools

import numpy as np
import pytest

from ecommerce_ner.online_ltr import (
    ContextualTopKRanker,
    FullInfoFTPLRanker,
    TopKFeedbackRanker,
    dcg,
    dcg_gain,
    ndcg,
    pairwise_loss,
    ranks_of,
    sum_loss,
)


def test_measures_and_sumloss_pairwise_regret_equivalence():
    rng = np.random.default_rng(0)
    m = 6
    sigma = np.array([2, 0, 5, 1, 4, 3])
    assert list(ranks_of(sigma)) == [2, 4, 1, 6, 5, 3]
    R = np.array([1, 0, 1, 0, 0, 1])
    assert ndcg(np.argsort(-R, kind="stable"), R) == pytest.approx(1.0)
    assert dcg(sigma, R) == pytest.approx(1 / np.log2(2) + 1 / np.log2(3) + 1 / np.log2(4))

    # Eq. 2 (Ailon 2014): for binary R, SumLoss - PairwiseLoss depends only on R,
    # so the two measures give identical regret for any sequence.
    for _ in range(20):
        R = rng.integers(0, 2, size=m)
        a, b = rng.permutation(m), rng.permutation(m)
        assert sum_loss(a, R) - pairwise_loss(a, R) == pytest.approx(sum_loss(b, R) - pairwise_loss(b, R))


def _run_block(seed, R_block, k, gain):
    """Play one block of Algorithm 1 and return its relevance estimate R̂."""
    T, m = len(R_block), R_block.shape[1]
    ranker = TopKFeedbackRanker(m=m, k=k, horizon=T, n_blocks=1, gain=gain, random_state=seed)
    for t in range(T):
        sigma = ranker.rank()
        ranker.observe(R_block[t][sigma[:k]])
    return ranker.s_hat


@pytest.mark.parametrize("k,gain", [(1, "identity"), (3, "identity"), (2, "dcg")])
def test_block_estimate_is_unbiased(k, gain):
    """Lemma 7: R̂ from the exploration rounds is unbiased for the block-average relevance."""
    rng = np.random.default_rng(1)
    T, m = 12, 7
    R_block = rng.integers(0, 3, size=(T, m)).astype(float)
    target = (dcg_gain(R_block) if gain == "dcg" else R_block).mean(axis=0)
    est = np.mean([_run_block(s, R_block, k, gain) for s in range(4000)], axis=0)
    assert np.allclose(est, target, atol=0.12)


def test_algorithm1_schedule_and_learning():
    """Each block has exactly ceil(m/k) exploration rounds, and the ranker finds the relevant items."""
    rng = np.random.default_rng(2)
    m, k, T, K = 10, 2, 3000, 60
    true_R = np.zeros(m)
    true_R[[7, 3, 9]] = 1
    ranker = TopKFeedbackRanker(m=m, k=k, horizon=T, n_blocks=K, gain="dcg", random_state=0)
    for _ in range(T):
        R = np.where(rng.random(m) < 0.1, 1 - true_R, true_R)
        sigma = ranker.rank()
        ranker.observe(R[sigma[:k]])
    assert ranker.n_explore_rounds == K * 5
    assert set(np.argsort(-ranker.s_hat)[:3]) == {3, 7, 9}
    with pytest.raises(RuntimeError):
        ranker.rank()


def test_full_info_ftpl_converges():
    m, T = 8, 500
    R = np.array([0, 1, 0, 0, 1, 0, 0, 0])
    ranker = FullInfoFTPLRanker(m=m, horizon=T, random_state=0)
    for _ in range(T):
        ranker.rank()
        ranker.observe_full(R)
    assert set(ranker.rank()[:2]) == {1, 4}


def _true_grad(surrogate, X, s, R, smoothing=0.01):
    if surrogate == "squared":
        g = 2 * (s - R)
    elif surrogate == "kl":
        g = np.exp(s) - np.exp(R)
    elif surrogate == "svm":
        g = np.zeros_like(s)
        for i, j in itertools.permutations(range(len(s)), 2):
            if R[i] > R[j] and 1 + s[j] > s[i]:
                g[j] += 1
                g[i] -= 1
    else:  # -SmoothDCG@1
        e = np.exp((s - s.max()) / smoothing)
        q = e / e.sum()
        g = -np.sum([dcg_gain(R[i]) * q[i] * (np.eye(len(s))[i] - q) / smoothing for i in range(len(s))], axis=0)
    return X.T @ g


@pytest.mark.parametrize("surrogate", ["squared", "kl", "svm", "smoothdcg"])
def test_gradient_estimators_are_exactly_unbiased(surrogate):
    """E[z̃] over P_t equals the true surrogate gradient (Sec. 3.2), with the exact denominators."""
    rng = np.random.default_rng(3)
    m, d, gamma = 5, 4, 0.2
    X = rng.normal(size=(m, d))
    R = rng.integers(0, 3, size=m).astype(float)
    ranker = ContextualTopKRanker(d=d, surrogate=surrogate, practical_denominator=False, smoothing=0.5)
    ranker.w = rng.normal(size=d) * 0.3
    s = X @ ranker.w
    sigma_det = np.argsort(-s, kind="stable")

    expected = np.zeros(d)
    k = ranker.k
    for top in itertools.permutations(range(m), k):
        rest = [i for i in range(m) if i not in top]
        sigma = np.array(list(top) + rest)
        # Probability of this ordered top-k prefix under P_t.
        match = all(sigma[i] == sigma_det[i] for i in range(k))
        n_prefixes = np.prod(np.arange(m - k + 1, m + 1))
        prob = (1 - gamma) * match + gamma / n_prefixes
        expected += prob * ranker.gradient_estimate(X, s, sigma_det, sigma, gamma, R[sigma[:k]])

    assert np.allclose(expected, _true_grad(surrogate, X, s, R, smoothing=0.5), atol=1e-9)


def test_contextual_ranker_learns_linear_relevance():
    """With top-1 feedback, Alg. 2 (KL surrogate) beats random ranking on a linear model.

    Uses the paper's eta = 0.01 / t^{2/3}: the KL gradient carries e^{s}, so large
    steps push w to the ball boundary where e^{s} explodes and OGD oscillates.
    """
    rng = np.random.default_rng(4)
    m, d, T = 10, 6, 6000
    w_star = rng.normal(size=d)
    ranker = ContextualTopKRanker(d=d, surrogate="kl", random_state=0)
    late_ndcg, rand_ndcg = [], []
    for t in range(T):
        X = rng.normal(size=(m, d))
        R = np.clip(np.round(X @ w_star / 2), 0, 3)
        sigma = ranker.rank(X)
        ranker.observe(R[sigma[: ranker.k]])
        if t >= T - 1000:
            late_ndcg.append(ndcg(np.argsort(-(X @ ranker.w)), R, 5))
            rand_ndcg.append(ndcg(rng.permutation(m), R, 5))
    assert np.mean(late_ndcg) > np.mean(rand_ndcg) + 0.2


def test_contextual_ranker_rejects_insufficient_feedback():
    with pytest.raises(ValueError):
        ContextualTopKRanker(d=3, surrogate="svm", k=1)
