"""Level-1 extras: Zhang & Tewari (2023) NeighborhoodWatch2 arm, equal-budget tuning, LETOR loading.

The NW2 tests check the claims Algorithm 1 relies on by exact enumeration over the
reduced action set C (small m, n): the local-observability decomposition v^{ak}
(Definition 8 / Theorem 12 / Lemma 13), unbiasedness of the loss-difference
estimator Ẑ_tka (line 9), the bias term beta_tka (line 10), the stationary
distribution (line 5), and the sampling distribution P_t (line 6, Monte Carlo).
"""

import itertools
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pytest

from ecommerce_ner.ltr_envs import (
    PaperE1Env,
    TopKFeedbackGuard,
    find_letor_file,
    load_letor,
    make_env,
)
from ecommerce_ner.ranking_bandits import (
    CONTEXTUAL_ARMS,
    NONCONTEXTUAL_ARMS,
    NeighborhoodWatchPrecisionRanker,
    make_noncontextual_arm,
)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
import level1_benchmark as lb  # noqa: E402

LETOR_DIR = REPO / "data_processed" / "letor"


# ---------------------------------------------------------------------------
# NW2 helpers
# ---------------------------------------------------------------------------

def _nw2(m=5, n=2, T=1000, **kw) -> NeighborhoodWatchPrecisionRanker:
    return NeighborhoodWatchPrecisionRanker(m=m, k=1, horizon=T, n=n, random_state=0, **kw)


def _actions(arm):
    """All of C = {(set index s, top item z in S_s)}."""
    return [(s, int(z)) for s in range(arm.n_sets) for z in arm.sets[s]]


def _loss(arm, s, R):
    """Negated P@n (unnormalised) of any ranking whose top-n set is S_s."""
    return -float(np.sum(np.asarray(R)[arm.sets[s]] > 0))


def _pair_set(arm):
    """(k, j, a) for every set k and neighbour column j (a = nbr[k, j])."""
    return [(k, j, int(arm.nbr[k, j])) for k in range(arm.n_sets) for j in range(arm.nbr.shape[1])]


def _random_state(arm, rng, scale=1.0):
    """Put the arm in a generic state: random cumulative Z~, P~ from Algorithm 1 line 5."""
    arm.cum_z = rng.normal(scale=scale, size=arm.cum_z.shape)
    arm.p_tilde = arm.stationary(arm.q_matrix())
    return arm


# ---------------------------------------------------------------------------
# NW2: game structure (Sec. 8, Lemma 10)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m,n", [(5, 2), (6, 3), (4, 1), (5, 4)])
def test_nw2_reduced_action_set_and_neighbours(m, n):
    arm = _nw2(m, n)
    assert arm.n_sets == comb(m, n) and arm.n_actions == n * comb(m, n)       # |A|, |C| = n C(m, n)
    assert arm.nbr.shape == (arm.n_sets, n * (m - n))                         # |N_k ∩ A| - 1 = n(m - n)
    for k, j, a in _pair_set(arm):
        A, B = set(arm.sets[k].tolist()), set(arm.sets[a].tolist())
        x, y = int(arm.out_item[k, j]), int(arm.in_item[k, j])
        # Lemma 10: neighbours swap exactly one pair (x leaves, y enters).
        assert A - B == {x} and B - A == {y}
        assert arm.nbr[a, arm.rev[k, j]] == k                                 # reverse swap index
    # every neighbour of k appears exactly once
    for k in range(arm.n_sets):
        assert len(set(arm.nbr[k].tolist())) == arm.nbr.shape[1]


# ---------------------------------------------------------------------------
# NW2: local observability (Definition 8, Theorem 12, Lemma 13)
# ---------------------------------------------------------------------------

def test_nw2_v_function_decomposes_loss_differences_for_every_outcome():
    """sum_{c in C} v^{ak}(c, Phi_c(R)) = l_a(R) - l_k(R) for all R in {0,1}^m; v = 0 off N^+_{ak}."""
    arm = _nw2(5, 2)
    acts = _actions(arm)
    V = 0.0
    for R in itertools.product((0, 1), repeat=arm.m):
        R = np.array(R)
        for k, j, a in _pair_set(arm):
            total = 0.0
            for s, z in acts:
                val = arm.v(k, j, s, z, float(R[z]))     # top-1 feedback Phi = R(z)
                if val != 0.0:
                    assert s in (k, a)                   # supported on N^+_{ak} (Lemma 11)
                V = max(V, abs(val))
                total += val
            assert total == pytest.approx(_loss(arm, a, R) - _loss(arm, k, R))
    assert V == arm.V == 2.0 and V <= 4.0                                     # Lemma 13: V <= 4


# ---------------------------------------------------------------------------
# NW2: estimator (Algorithm 1, lines 6, 9, 10)
# ---------------------------------------------------------------------------

def _p_t(arm):
    return {(s, z): arm.action_prob(s, z) for s, z in _actions(arm)}


def test_nw2_sampling_distribution_sums_to_one_and_matches_line6():
    arm = _random_state(_nw2(5, 2, gamma=0.2), np.random.default_rng(0))
    P = _p_t(arm)
    assert sum(P.values()) == pytest.approx(1.0)
    for (s, z), p in P.items():
        rep = z == arm.sets[s, 0]
        assert p == pytest.approx((1 - arm.gamma) * arm.p_tilde[s] * rep + arm.gamma / arm.n_actions)


@pytest.mark.parametrize("m,n,gamma", [(5, 2, 0.2), (6, 3, 0.05), (4, 1, 0.5)])
def test_nw2_loss_difference_estimator_is_unbiased_exact(m, n, gamma):
    """E_{A_t ~ P_t}[Ẑ_tka] = P~_tk (l_a - l_k)(R_t), by exact enumeration over C (line 9)."""
    rng = np.random.default_rng(m * 10 + n)
    arm = _random_state(_nw2(m, n, gamma=gamma), rng)
    P = _p_t(arm)
    for _ in range(4):
        R = rng.integers(0, 2, size=m)
        expect = np.zeros_like(arm.cum_z)
        for (s, z), p in P.items():
            rows, cols, vals = arm.z_hat_entries(s, z, float(R[z]), p)
            np.add.at(expect, (rows, cols), p * vals)
        for k, j, a in _pair_set(arm):
            target = arm.p_tilde[k] * (_loss(arm, a, R) - _loss(arm, k, R))
            assert expect[k, j] == pytest.approx(target, abs=1e-12)


def test_nw2_z_hat_entries_match_definition():
    """Sparse Ẑ entries = P~_k v^{ak}(A_t, Phi_t) / P_{t,A_t} on every (k, a) pair (line 9)."""
    arm = _random_state(_nw2(5, 2, gamma=0.3), np.random.default_rng(3))
    P = _p_t(arm)
    for (s, z), p in P.items():
        for phi in (0.0, 1.0):
            dense = np.zeros_like(arm.cum_z)
            rows, cols, vals = arm.z_hat_entries(s, z, phi, p)
            np.add.at(dense, (rows, cols), vals)
            for k, j, a in _pair_set(arm):
                assert dense[k, j] == pytest.approx(arm.p_tilde[k] * arm.v(k, j, s, z, phi) / p)


def test_nw2_beta_matches_line10_by_enumeration():
    """beta_tka = eta V^2 sum_{b in N^+_{ak}} P~_k^2 / P_tb, N^+_{ak} = all actions of sets a and k."""
    arm = _random_state(_nw2(5, 2, gamma=0.1, eta=0.05), np.random.default_rng(4))
    P = _p_t(arm)
    beta = arm.beta()
    for k, j, a in _pair_set(arm):
        nplus = [(s, z) for s, z in P if s in (a, k)]
        assert len(nplus) == 2 * arm.n
        direct = arm.eta * arm.V ** 2 * sum(arm.p_tilde[k] ** 2 / P[c] for c in nplus)
        assert beta[k, j] == pytest.approx(direct, rel=1e-10)


def test_nw2_stationary_distribution_line5():
    """P~^T = P~^T Q_t with Q from line 4 (rows on N_k ∩ A, softmax of -eta sum Z~)."""
    arm = _random_state(_nw2(6, 3), np.random.default_rng(5), scale=30.0)
    q = arm.q_matrix()
    Q = np.zeros((arm.n_sets, arm.n_sets))
    cols = np.concatenate([np.arange(arm.n_sets)[:, None], arm.nbr], axis=1)
    for k in range(arm.n_sets):
        Q[k, cols[k]] = q[k]
    assert np.allclose(Q.sum(axis=1), 1.0)
    p = arm.stationary(q)
    assert p.min() >= 0 and p.sum() == pytest.approx(1.0)
    assert np.allclose(p @ Q, p, atol=1e-9)
    # dense reference: left eigenvector for eigenvalue 1
    w, vl = np.linalg.eig(Q.T)
    ref = np.real(vl[:, np.argmin(np.abs(w - 1))])
    assert np.allclose(p, ref / ref.sum(), atol=1e-8)


def test_nw2_sampling_monte_carlo_matches_p_t_and_estimator_mean():
    """rank() draws A_t ~ P_t (line 7): empirical frequencies and the Ẑ mean match exact values."""
    m, n = 4, 2
    arm = _random_state(_nw2(m, n, gamma=0.3), np.random.default_rng(6))
    P = _p_t(arm)
    R = np.array([1, 0, 1, 1])
    p_tilde, cum_z = arm.p_tilde.copy(), arm.cum_z.copy()
    counts = {c: 0 for c in P}
    z_sum = np.zeros_like(cum_z)
    N = 20000
    for _ in range(N):
        arm.p_tilde, arm.cum_z = p_tilde, cum_z            # freeze the state; only sample
        arm.stationary = lambda q, p0=None: p_tilde         # noqa: E731  (skip the solve)
        sigma = arm.rank()
        s, z, p_at, _ = arm._pending
        arm._pop()
        assert sigma[0] == z and set(sigma[:n].tolist()) == set(arm.sets[s].tolist())
        counts[(s, z)] += 1
        rows, cols, vals = arm.z_hat_entries(s, z, float(R[z]), p_at, p_tilde)
        np.add.at(z_sum, (rows, cols), vals)
    for c, p in P.items():
        se = np.sqrt(p * (1 - p) / N)
        assert abs(counts[c] / N - p) < 5 * se + 1e-4
    for k, j, a in _pair_set(arm):
        target = p_tilde[k] * (_loss(arm, a, R) - _loss(arm, k, R))
        assert abs(z_sum[k, j] / N - target) < 0.05


def test_nw2_theory_parameters_theorem14():
    arm = _nw2(5, 2, T=10 ** 6)
    K = arm.n_actions
    assert arm.eta == pytest.approx(np.sqrt(np.log(K) / 10 ** 6) / 2.0)
    assert arm.gamma == pytest.approx(min(1.0, arm.eta * K * 2.0))
    assert _nw2(20, 5, T=10000).gamma == 1.0        # clipped: T << K^2 log K at m = 20


def test_nw2_theory_gamma_is_uniform_below_k2logk():
    """Theorem 14's gamma = eta K V = K sqrt(log K / T) >= 1 for T < K^2 log K: P_t is uniform on C.

    This is why "top-n set right > 50% of the time at T = 3000" is unreachable for m = 6,
    n = 2 (K = 30, K^2 log K ~ 3061). Lattimore & Szepesvari (arXiv:1805.09247, App. B) note
    that their bound is trivial for n < K^2 log(K / delta). A hand-set gamma = 0.05,
    10 eta_theory instead breaks their assumption (a), eta |Ẑ| <= eta V K / gamma <= 1.
    """
    arm = _nw2(6, 2, T=3000)
    K = arm.n_actions
    assert K == 30 and 3000 < K ** 2 * np.log(K) and arm.gamma == 1.0
    probs = [arm.action_prob(s, z) for s, z in _actions(arm)]
    assert np.allclose(probs, 1.0 / K)
    off = _nw2(6, 2, T=3000, gamma=0.05, eta_scale=10.0)
    assert off.eta * off.V * off.n_actions / off.gamma > 100          # assumption (a) violated


def test_nw2_estimator_bounds_hold_at_theory_parameters():
    """For T >= K^2 log K: eta |Ẑ_tka| <= 1 and eta beta_tka <= 1 every round (LS App. B, (a)-(b))."""
    m, n, T = 4, 2, 4000
    arm = _nw2(m, n, T=T)
    assert T >= arm.n_actions ** 2 * np.log(arm.n_actions) and arm.gamma < 1
    rng = np.random.default_rng(1)
    means = np.array([0.9, 0.1, 0.8, 0.2])
    for _ in range(300):
        R = (rng.random(m) < means).astype(float)
        sigma = arm.rank()
        s, top, p_at, _ = arm._pending
        _, _, vals = arm.z_hat_entries(s, top, float(R[top] > 0), p_at)
        assert arm.eta * np.abs(vals).max() <= 1 + 1e-12
        assert arm.eta * arm.beta().max() <= 1 + 1e-12
        arm.observe(R[sigma[:1]])


def _play_nw2(m, n, T, means, seed=7, **kw):
    rng = np.random.default_rng(seed)
    R_all = (rng.random((T, m)) < means).astype(float)
    arm = make_noncontextual_arm("zt_nw2", m, 1, T, 1.0, 0, n=n, **kw)
    guard = TopKFeedbackGuard(arm, k=1)
    best = sorted(np.argsort(-means)[:n].tolist())
    gain, hits = 0.0, 0
    for t in range(T):
        sigma = guard.play(R_all[t])
        gain += R_all[t][sigma[:n]].sum()
        hits += t >= T // 2 and sorted(sigma[:n].tolist()) == best
    regret = R_all[:, best].sum() - gain                  # P@n regret vs best fixed n-set (unnormalised)
    uniform_regret = R_all[:, best].sum() - R_all.sum() * n / m
    best_idx = np.flatnonzero((arm.sets == best).all(axis=1))[0]
    return arm, guard, regret / uniform_regret, hits / (T - T // 2), best_idx


def test_nw2_learns_precision_at_n_under_guard():
    """Past T = K^2 log K, Theorem 14's parameters learn from top-1 feedback alone.

    m = 4, n = 2: K = 12, K^2 log K ~ 358 < T = 4000, gamma ~ 0.3. Regret stays below
    that of uniform play, and P~ peaks on the best set. With LS's beta (line 10), P~ on the
    best set levels off near 0.5 (see class docstring). The beta = 0 variant (LS Remark 2,
    expected-regret bound) concentrates on it, so the second half of play mostly
    shows the best set, capped near (1 - gamma) + gamma / |C|.
    """
    means = np.array([0.9, 0.1, 0.8, 0.2])
    arm, guard, ratio, _, best = _play_nw2(4, 2, 4000, means)
    assert guard.max_revealed == 1
    assert ratio < 0.9 and np.argmax(arm.p_tilde) == best
    arm, guard, ratio, hit, best = _play_nw2(4, 2, 4000, means, bias_correction=False)
    assert guard.max_revealed == 1
    assert ratio < 0.75 and arm.p_tilde[best] > 0.9
    assert hit > 0.5                                     # uniform would be 1/C(4,2) = 0.167


# ---------------------------------------------------------------------------
# Tuning (experiments/level1_benchmark.py tune / level1 --tuned)
# ---------------------------------------------------------------------------

def test_every_arm_has_equal_size_grid_with_default_first():
    for arm in set(NONCONTEXTUAL_ARMS) | set(CONTEXTUAL_ARMS):
        if arm in lb.NO_HYPERPARAMETERS:
            continue
        for G in (1, 3, 5, 9):
            grid = lb.tuning_grid(arm, G)
            assert len(grid) == G and grid[0] == {}
            assert len({json.dumps(c, sort_keys=True) for c in grid}) == G
    with pytest.raises(ValueError):
        lb.tuning_grid("alg1", 10)


def test_every_grid_config_constructs_its_arm():
    for arm in NONCONTEXTUAL_ARMS:
        for cfg in lb.tuning_grid(arm, 9) if arm not in lb.NO_HYPERPARAMETERS else [{}]:
            kw = lb.resolve_arm_kwargs(arm, cfg)
            if arm == "zt_nw2":
                kw["n"] = 2
            make_noncontextual_arm(arm, 6, 1, 500, 1.0, 0, **kw)
    from ecommerce_ner.ranking_bandits import make_contextual_arm
    for arm in CONTEXTUAL_ARMS:
        for cfg in lb.tuning_grid(arm, 9) if arm not in lb.NO_HYPERPARAMETERS else [{}]:
            a = make_contextual_arm(arm, 4, 2, 500, 2.0, 0, **lb.resolve_arm_kwargs(arm, cfg))
            if arm.startswith("alg2_") and "eta0" in cfg:
                assert a.eta(8) == pytest.approx(cfg["eta0"] / 4)          # eta0 / t^(2/3)


def test_tune_then_level1_tuned_end_to_end(tmp_path):
    tuned_path = tmp_path / "tuned.json"
    common = ["--envs", "e2", "--k", "1", "--arms", "egreedy", "cascade_ucb1", "random",
              "--horizon", "300", "--m", "6", "--checkpoints", "3", "--workers", "1"]
    tune = lb.main(["tune", *common, "--seeds", "2", "--grid-size", "3", "--output", str(tuned_path)])
    assert tune["seeds"] == [1000, 1001] and tune["untuned_arms"] == ["random"]
    sel = tune["selection"]["e2"]["1"]
    assert set(sel) == {"egreedy", "cascade_ucb1"}
    for arm, entry in sel.items():
        scores = [r["score"] for r in entry["grid"]]
        assert len(scores) == 3 and entry["index"] == int(np.argmin(scores))
        assert entry["config"] == lb.tuning_grid(arm, 3)[entry["index"]]
    out = lb.main(["level1", *common, "--seeds", "2", "--tuned", str(tuned_path),
                   "--output", str(tmp_path / "level1.json")])
    by_arm = {r["arm"]: r for r in out["results"]}
    assert by_arm["random"]["config_source"] == "untuned (no hyperparameters)"
    for arm in ("egreedy", "cascade_ucb1"):
        assert by_arm[arm]["config"] == sel[arm]["config"]
        assert by_arm[arm]["config_source"].startswith("tuned")
    assert by_arm["egreedy"]["seeds"] == [0, 1]          # evaluation seeds disjoint from tuning seeds


def test_level1_runs_nw2_through_guard(tmp_path):
    out = lb.main(["level1", "--envs", "e1", "--k", "1", "3", "--arms", "zt_nw2", "--horizon", "60",
                   "--m", "6", "--precision-n", "2", "--seeds", "1", "--checkpoints", "2", "--workers", "1",
                   "--output", str(tmp_path / "l1.json")])
    for r in out["results"]:
        assert r["arm"] == "zt_nw2" and r["feedback"]["max_revealed_per_round"] <= r["k"]


# ---------------------------------------------------------------------------
# LETOR loader
# ---------------------------------------------------------------------------

LETOR_SAMPLE = """\
2 qid:10 1:0.5 2:0.1 3:1.0 #docid = GX1 inc = 1 prob = 0.5
0 qid:10 1:0.0 2:0.2 3:0.0 #docid = GX2 inc = 0.2 prob = 0.1
1 qid:7 1:0.3 3:0.4 #docid = GX3 inc = 1 prob = 0.3
0 qid:10 1:1.0 2:0.0 3:0.5 #docid = GX4 inc = 1 prob = 0.2
"""


def test_load_letor_groups_queries_and_parses_comments(tmp_path):
    d = tmp_path / "MQX" / "Fold1"
    d.mkdir(parents=True)
    (d / "train.txt").write_text(LETOR_SAMPLE)
    data = load_letor(find_letor_file(tmp_path, "MQX", 1, "train"))
    assert list(data.qids) == [10, 7] and list(data.offsets) == [0, 3, 4]
    X, y = data.query(0)
    assert list(y) == [2, 0, 0] and X.shape == (3, 3) and X[2, 0] == 1.0
    X, y = data.query(1)
    assert list(y) == [1] and X[0, 1] == 0.0
    env = make_env("e4_letor", letor_dir=str(tmp_path), dataset="MQX", fold=1, split="train")
    Xr, Rr = env.sample_round(np.random.default_rng(0))
    assert Xr.shape[1] == 3 and env.max_grade == 2


@pytest.mark.parametrize("dataset,n_queries,n_docs", [("MQ2007", 1692, 69623), ("MQ2008", 784, 15211)])
def test_letor40_files_match_published_statistics(dataset, n_queries, n_docs):
    """Fold<i> train + vali + test partition all queries (LETOR 4.0: 46 features, grades 0-2)."""
    if not (LETOR_DIR / dataset / "Fold1" / "train.txt").exists():
        pytest.skip(f"{dataset} not downloaded")
    for fold in range(1, 6):
        qids, docs = set(), 0
        for split in ("train", "vali", "test"):
            data = load_letor(find_letor_file(LETOR_DIR, dataset, fold, split))
            assert data.X.shape[1] == 46 and set(np.unique(data.y)) <= {0, 1, 2}
            assert not qids & set(data.qids.tolist())
            qids |= set(data.qids.tolist())
            docs += len(data.y)
        assert len(qids) == n_queries and docs == n_docs


# ---------------------------------------------------------------------------
# Audit regressions: findings 8, 9 (online_ltr.py) and 23 (ranking_bandits.py)
# ---------------------------------------------------------------------------

def test_finding8_contextual_arms_survive_one_document_lists():
    """alg2_svm needs a top-2 pair. A 1-document query gives a zero gradient, not a crash."""
    from ecommerce_ner.online_ltr import ContextualTopKRanker
    from ecommerce_ner.ranking_bandits import make_contextual_arm

    svm = ContextualTopKRanker(d=3, surrogate="svm", random_state=0)
    svm.w = np.array([0.1, -0.2, 0.3])
    svm.rank(np.ones((1, 3)))
    svm.observe(np.array([1.0]))                          # only one value can be revealed
    assert np.array_equal(svm.w, [0.1, -0.2, 0.3])
    sigma = svm.rank(np.eye(3))
    with pytest.raises(ValueError):                       # a 3-doc list must still reveal 2
        svm.observe(np.array([1.0]))
    assert len(sigma) == 3

    rng = np.random.default_rng(0)
    for arm_name in CONTEXTUAL_ARMS:
        arm = make_contextual_arm(arm_name, 4, 5, 200, 2.0, 0)
        guard = TopKFeedbackGuard(arm, k=5, contextual=True)
        for m in (1, 3, 1, 2, 7, 1):
            X, R = rng.random((m, 4)), rng.integers(0, 3, size=m).astype(float)
            assert sorted(guard.play(R, X).tolist()) == list(range(m))


def test_finding8_level1_letor_run_with_single_document_query(tmp_path):
    d = tmp_path / "MQX" / "Fold1"
    d.mkdir(parents=True)
    (d / "train.txt").write_text("1 qid:1 1:0.5 2:0.1 3:1.0\n" + LETOR_SAMPLE)   # qid 1: one document
    out = lb.main(["level1", "--envs", "e4_letor", "--letor-dir", str(tmp_path), "--letor-dataset", "MQX",
                   "--k", "2", "--ctx-arms", "alg2_svm", "--ctx-horizon", "60", "--seeds", "1",
                   "--checkpoints", "2", "--workers", "1", "--output", str(tmp_path / "l1.json")])
    assert [r["arm"] for r in out["results"]] == ["alg2_svm"]


def test_finding9_alg2_kl_stays_finite_on_unnormalised_features():
    """Raw MSLR-scale features: e^{Xw} overflows. The log-domain step keeps w finite and on the ball."""
    from ecommerce_ner.online_ltr import ContextualTopKRanker

    rng = np.random.default_rng(0)
    arm = ContextualTopKRanker(d=5, surrogate="kl", eta=0.01, gamma=0.1, random_state=0)
    ws = []
    for _ in range(40):
        X = rng.random((8, 5)) * 1e5
        sigma = arm.rank(X)
        arm.observe(rng.integers(0, 3, size=8)[sigma[:1]].astype(float))
        assert np.all(np.isfinite(arm.w)) and np.linalg.norm(arm.w) <= arm.radius * (1 + 1e-12)
        ws.append(arm.w.copy())
    assert np.linalg.norm(ws[-1]) > 0 and len({tuple(np.round(w, 9)) for w in ws}) > 1   # not frozen


def test_finding9_kl_log_domain_step_equals_plain_step_without_overflow():
    from ecommerce_ner.online_ltr import ContextualTopKRanker

    rng = np.random.default_rng(1)
    a = ContextualTopKRanker(d=4, surrogate="kl", eta=0.05, gamma=0.2, random_state=3)
    b = ContextualTopKRanker(d=4, surrogate="kl", eta=0.05, gamma=0.2, random_state=3)
    for _ in range(30):
        X = rng.random((6, 4))
        sa, sb = a.rank(X), b.rank(X)
        assert np.array_equal(sa, sb)
        rel = rng.integers(0, 3, size=6)[sa[:1]].astype(float)
        Xp, s, sd, sig, g = b._pending
        z = b.gradient_estimate(Xp, s, sd, sig, g, rel)
        b._pending = None
        w = b.w - 0.05 * z
        nrm = np.linalg.norm(w)
        b.w = w if nrm <= b.radius else w * (b.radius / nrm)
        a.observe(rel)
        assert np.allclose(a.w, b.w, rtol=1e-12, atol=1e-14)


def test_finding9_projection_raises_on_non_finite_weights():
    from ecommerce_ner.online_ltr import _project_ball

    with pytest.raises(FloatingPointError):
        _project_ball(np.array([1.0, np.nan]), 10.0)
    with pytest.raises(FloatingPointError):
        _project_ball(np.array([np.inf, 0.0]), 10.0)
    big = np.array([3e200, 4e200])                       # ||w||^2 overflows; the norm must not
    assert np.allclose(_project_ball(big, 10.0), [6.0, 8.0])


def test_finding9_level1_letor_normalises_by_default():
    for mode in ("level1", "tune"):
        assert lb.build_parser().parse_args([mode, "--envs", "e4_letor"]).letor_normalize == "query"


def test_finding23_alg2_feedback_use_is_reported(tmp_path):
    """Algorithm 2 reads the top-1 (svm: top-2) of the k revealed values; the results say so."""
    from ecommerce_ner.ranking_bandits import make_contextual_arm

    arm = make_contextual_arm("alg2_squared", 4, 5, 100, 2.0, 0)
    guard = TopKFeedbackGuard(arm, k=5, contextual=True)
    rng = np.random.default_rng(0)
    for _ in range(10):
        guard.play(rng.integers(0, 3, size=8).astype(float), rng.random((8, 4)))
    summ = guard.summary()
    assert summ["revealed_total"] == 50 and summ["used_total"] == 10 and summ["feedback_used_per_round"] == 1

    out = lb.main(["level1", "--envs", "e4_synthetic", "--k", "1", "5", "--ctx-arms", "alg2_squared",
                   "alg2_svm", "cascade_linucb", "--ctx-horizon", "40", "--ctx-m", "8", "--seeds", "1",
                   "--checkpoints", "2", "--workers", "1", "--output", str(tmp_path / "l1.json")])
    by = {(r["arm"], r["k"]): r for r in out["results"]}
    assert by[("alg2_squared", 5)]["feedback"]["feedback_used_per_round"] == 1
    assert by[("alg2_squared", 5)]["feedback"]["used_total_mean"] == 40
    assert "top-1 of the k=5" in by[("alg2_squared", 5)]["feedback_note"]
    assert "top-2 of the k=5" in by[("alg2_svm", 5)]["feedback_note"]
    assert by[("alg2_squared", 1)]["feedback_note"] is None
    assert by[("cascade_linucb", 5)]["feedback_note"] is None
    assert by[("cascade_linucb", 5)]["feedback"]["used_total_mean"] == 200
