"""Tests for the Level-1 ranking-bandit arms, environments, feedback guard and runner."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ecommerce_ner.ltr_envs import (
    DriftingEnv,
    FeedbackLeakError,
    HindsightRegret,
    LetorEnv,
    OracleRegret,
    PaperE1Env,
    StochasticEnv,
    SwitchingEnv,
    SyntheticLinearEnv,
    TopKFeedbackGuard,
    find_letor_file,
    load_letor,
)
from ecommerce_ner.online_ltr import ContextualTopKRanker, FullInfoFTPLRanker
from ecommerce_ner.ranking_bandits import (
    CONTEXTUAL_ARMS,
    NONCONTEXTUAL_ARMS,
    _bernoulli_kl,
    kl_ucb_index,
    make_contextual_arm,
    make_noncontextual_arm,
    team_draft_interleave,
)

BENCH_PATH = Path(__file__).resolve().parents[1] / "experiments" / "level1_benchmark.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("level1_benchmark", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["level1_benchmark"] = module
    spec.loader.exec_module(module)
    return module


bench = _load_bench()


def _play(arm, R, k, contextual=False, X=None):
    guard = TopKFeedbackGuard(arm, k, contextual=contextual)
    return guard, guard.play(R, X)


@pytest.mark.parametrize("k", [1, 3])
def test_noncontextual_arms_return_valid_permutations(k):
    m, T = 8, 40
    R_all = PaperE1Env(m=m, n_relevant=3, flip_prob=0.1).sample(T, np.random.default_rng(0))
    for name in NONCONTEXTUAL_ARMS:
        arm = make_noncontextual_arm(name, m, k, T, random_state=1)
        guard = TopKFeedbackGuard(arm, k)
        for t in range(T):
            sigma = guard.play(R_all[t])       # validates the permutation
            assert sorted(sigma.tolist()) == list(range(m))
        assert guard.max_revealed <= k
        if name == "ftpl_full":
            assert guard.full_info and guard.n_full_info_rounds == T
        elif name != "random":
            assert guard.n_revealed == T * k


def test_contextual_arms_return_valid_permutations():
    env = SyntheticLinearEnv(d=4, m=7)
    rng = np.random.default_rng(0)
    env.reset(rng)
    for name in CONTEXTUAL_ARMS:
        arm = make_contextual_arm(name, env.d, 2, 30, env.max_grade, random_state=0)
        guard = TopKFeedbackGuard(arm, 2, contextual=True)
        for _ in range(30):
            X, R = env.sample_round(rng)
            sigma = guard.play(R, X)
            assert sorted(sigma.tolist()) == list(range(env.m))
        assert guard.max_revealed <= 2
    with pytest.raises(ValueError):
        make_contextual_arm("alg2_svm", 4, 1, 30)


class _SpyLearner:
    k = 2

    def __init__(self, m):
        self.m, self.seen = m, []

    def rank(self):
        return np.arange(self.m)[::-1].copy()

    def observe(self, values):
        self.seen.append(values)


def test_feedback_guard_catches_leaks():
    R = np.array([1.0, 0.0, 2.0, 1.0, 0.0])
    spy = _SpyLearner(5)
    guard = TopKFeedbackGuard(spy, k=2)
    for _ in range(3):
        guard.play(R)
    assert all(np.array_equal(v, [0.0, 1.0]) for v in spy.seen)   # R[[4, 3]]
    with pytest.raises(ValueError):
        spy.seen[0][0] = 5.0                                     # read-only copy
    assert guard.summary()["revealed_total"] == 6 and guard.max_revealed == 2

    sigma = np.arange(5)
    with pytest.raises(FeedbackLeakError):
        guard.check(sigma, R, R[sigma])                          # full vector offered
    with pytest.raises(FeedbackLeakError):
        guard.check(sigma, R, R[[2, 3]])                         # not the learner's own top-2
    with pytest.raises(FeedbackLeakError):
        TopKFeedbackGuard(_SpyLearner(5), k=1)                   # learner wants more than the budget
    with pytest.raises(ValueError):
        TopKFeedbackGuard(type("Bad", (), {"rank": lambda self: np.array([0, 0, 1, 2, 3])})(), 2).play(R)

    full = FullInfoFTPLRanker(m=5, horizon=10, random_state=0)
    g = TopKFeedbackGuard(full, k=1)
    g.play(R)
    assert g.full_info and g.n_full_info_rounds == 1 and g.n_revealed == 0


def test_hindsight_and_oracle_regret_hand_checked():
    tracker = HindsightRegret(m=3, precision_n=1)
    sigma = np.array([1, 0, 2])
    for R in ([1, 0, 0], [0, 1, 0], [1, 0, 0]):
        tracker.update(sigma, np.array(R, dtype=float))
    # Best fixed ranking puts item 0 (2 wins) first, item 1 second.
    reg = tracker.regret()
    assert reg["dcg"] == pytest.approx((2 + 1 / np.log2(3)) - (1 + 2 / np.log2(3)))
    assert reg["sumloss"] == pytest.approx(5 - 4)
    assert reg["precision"] == pytest.approx(2 - 1)

    oracle = OracleRegret(precision_n=1)
    oracle.update(np.array([2, 1, 0]), np.array([0.0, 2.0, 1.0]))
    reg = oracle.regret()
    assert reg["dcg"] == pytest.approx((3 + 1 / np.log2(3)) - (1 + 3 / np.log2(3)))
    assert reg["sumloss"] == pytest.approx((1 * 1 + 2 * 2) - (2 * 1 + 1 * 2))
    assert reg["precision"] == pytest.approx(0.0)


def _final_dcg_regret(name, R_all, k, seed=0, **kw):
    T, m = R_all.shape
    arm = make_noncontextual_arm(name, m, k, T, random_state=seed, **kw)
    guard, tracker = TopKFeedbackGuard(arm, k), HindsightRegret(m)
    for t in range(T):
        tracker.update(guard.play(R_all[t]), R_all[t])
    return tracker.regret()["dcg"]


def test_bandit_arms_learn_stochastic_environment():
    means = np.array([0.9, 0.1, 0.1, 0.85, 0.1, 0.1, 0.8, 0.1, 0.1, 0.1])
    R_all = StochasticEnv(m=10, means=means).sample(1500, np.random.default_rng(3))
    rand = _final_dcg_regret("random", R_all, 2)
    for name in ("cascade_ucb1", "cascade_klucb", "pbm_ucb", "toprank", "egreedy", "alg1", "ranked_exp3"):
        kw = {"reward": "relevance"} if name == "ranked_exp3" else {}
        assert _final_dcg_regret(name, R_all, 2, **kw) < 0.5 * rand, name


def test_contextual_cascade_linucb_beats_random():
    env = SyntheticLinearEnv(d=5, m=10)
    rng = np.random.default_rng(1)
    env.reset(rng)
    trackers = {}
    for name in ("cascade_linucb", "pdgd", "random"):
        arm = make_contextual_arm(name, env.d, 3, 1500, env.max_grade, random_state=0)
        guard, trackers[name] = TopKFeedbackGuard(arm, 3, contextual=True), OracleRegret()
        r = np.random.default_rng(7)
        for _ in range(1500):
            X, R = env.sample_round(r)
            trackers[name].update(guard.play(R, X), R)
    assert trackers["cascade_linucb"].ndcg_sum > trackers["random"].ndcg_sum * 1.3
    assert trackers["pdgd"].ndcg_sum > trackers["random"].ndcg_sum * 1.2


def test_kl_ucb_index_and_interleaving():
    mean, n = np.array([0.2, 0.5, 0.9]), np.array([10.0, 3.0, 50.0])
    u = kl_ucb_index(mean, n, level=2.0)
    assert np.all(u >= mean) and np.allclose(n * _bernoulli_kl(mean, u), 2.0, atol=1e-3)

    rng = np.random.default_rng(0)
    a, b = rng.permutation(9), rng.permutation(9)
    sigma, team = team_draft_interleave(a, b, rng)
    assert sorted(sigma.tolist()) == list(range(9)) and abs(np.sum(team == 0) - np.sum(team == 1)) <= 1


def test_environments_shapes_and_regimes():
    rng = np.random.default_rng(0)
    for env in (PaperE1Env(), StochasticEnv(max_grade=3), SwitchingEnv(n_segments=3), DriftingEnv()):
        R = env.sample(300, rng)
        assert R.shape == (300, env.m) and R.min() >= 0 and R.max() <= env.max_grade
    R = SwitchingEnv(m=10, n_relevant=3, n_segments=2, flip_prob=0.0).sample(100, rng)
    assert (R[:50] == R[0]).all() and (R[50:] == R[50]).all()


def test_letor_loader_parses_svmlight_fixture(tmp_path):
    root = tmp_path / "MQ2007" / "Fold1"
    root.mkdir(parents=True)
    (root / "train.txt").write_text(
        "2 qid:10 1:0.5 2:0.1 4:1.0 #docid = GX000-00 inc = 1 prob = 0.1\n"
        "0 qid:10 1:0.0 3:0.3 #docid = GX000-01\n"
        "1 qid:7 1:1.0 2:1.0 3:1.0 4:1.0\n"
        "0 qid:7 2:0.2\n"
        "0 qid:7 1:0.4\n"
        "0 qid:3 1:0.9 4:0.9\n"
    )
    path = find_letor_file(tmp_path, "MQ2007", 1, "train")
    data = load_letor(path)
    assert data.n_queries == 3 and list(data.qids) == [10, 7, 3]
    X, y = data.query(1)
    assert X.shape == (3, 4) and list(y) == [1, 0, 0]
    assert np.allclose(data.query(0)[0][0], [0.5, 0.1, 0.0, 1.0])

    normed = load_letor(path, normalize="query")
    assert np.allclose(normed.query(1)[0][:, 0], [1.0, 0.0, 0.4])

    env = LetorEnv(data, skip_all_zero=True)
    assert env.d == 4 and env.max_grade == 2
    X, R = env.sample_round(np.random.default_rng(0))
    assert R.max() > 0 and len(X) == len(R)
    with pytest.raises(FileNotFoundError):
        find_letor_file(tmp_path, "MQ2008", 1, "train")


def test_exact_denominator_estimators_unbiased_in_runner_helpers():
    rng = np.random.default_rng(5)
    m, d, gamma = 5, 3, 0.3
    X, R = rng.normal(size=(m, d)), rng.integers(0, 3, size=m).astype(float)
    for surrogate in ("squared", "kl", "svm", "smoothdcg"):
        est = ContextualTopKRanker(d=d, surrogate=surrogate, practical_denominator=False, smoothing=0.5)
        s = X @ (rng.normal(size=d) * 0.3)
        mean, var = bench.estimator_moments(est, X, s, R, gamma)
        assert np.allclose(mean, bench.true_surrogate_gradient(surrogate, X, s, R, 0.5), atol=1e-9)
        assert var >= 0


def test_runner_modes_write_json(tmp_path):
    out = tmp_path / "l1.json"
    bench.main(["level1", "--seeds", "2", "--workers", "1", "--horizon", "150", "--ctx-horizon", "150",
                "--m", "8", "--ctx-m", "6", "--d", "4", "--k", "2", "--envs", "e1", "e2", "e4_synthetic",
                "--arms", "alg1", "ftpl_full", "cascade_ucb1", "random",
                "--ctx-arms", "alg2_svm", "pdgd", "random", "--checkpoints", "5", "--output", str(out)])
    res = json.loads(out.read_text())
    assert {(r["env"], r["arm"]) for r in res["results"]} >= {("e1", "alg1"), ("e4_synthetic", "alg2_svm")}
    for r in res["results"]:
        assert r["n_seeds"] == 2 and len(r["cum_regret"]["dcg"]["mean"]) == len(r["checkpoints"])
        assert r["feedback"]["full_info"] or r["feedback"]["max_revealed_per_round"] <= 2

    out = tmp_path / "e1.json"
    bench.main(["e1", "--seeds", "2", "--workers", "1", "--horizon", "400", "--m", "8", "--n-relevant", "2",
                "--blocks", "5", "20", "--ks", "1", "2", "--k-blocks", "20", "--checkpoints", "4",
                "--output", str(out)])
    res = json.loads(out.read_text())
    assert set(res["fig1_blocks"]) == {"5", "20"} and "pass" in res["gate"]

    out = tmp_path / "gv.json"
    bench.main(["grad-variance", "--seeds", "1", "--workers", "1", "--ctx-m", "4", "--d", "3",
                "--t-values", "1", "20", "--n-contexts", "3", "--output", str(out)])
    res = json.loads(out.read_text())
    assert set(res["results"]) == {"squared", "kl", "svm", "smoothdcg"}
