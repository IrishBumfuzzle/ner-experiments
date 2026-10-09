"""Tests for the KG confidence gate: span-feature calibration, the Judge budget
in triage, and the closed loop's calibrator choice / stratified-test contract."""

import json

import numpy as np
import pytest

from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import ProductRecord
from ecommerce_ner.trainer import EcommerceNERTrainer

TITLES = [
    ("Spigen Tough Armor Designed for iPhone 14 Pro Max Case - Black", "Spigen", "Cell Phones & Accessories"),
    ("OtterBox Defender Series Case for Samsung Galaxy S22 Ultra, Black", "OtterBox", "Cell Phones & Accessories"),
    ("JETech Screen Protector for iPhone 13, Tempered Glass Film, 3-Pack", "JETech", "Cell Phones & Accessories"),
    ("Anker Power Bank 20000mAh Portable Charger with USB-C Cable", "Anker", "All Electronics"),
    ("Silicone Sport Band Compatible with Apple Watch Band, Pink", "", "AMAZON FASHION"),
    ("ESR Clear Case for iPad Air 5, Slim Hard PC Back Cover", "ESR", "Computers"),
    ("Belkin Wireless Charger Stand for iPhone 15 Pro, White", "Belkin", "All Electronics"),
    ("Caseology Leather Wallet Case for Google Pixel 8, Brown", "Caseology", "Cell Phones & Accessories"),
    ("UGREEN Car Mount Phone Holder for Galaxy A54, Black", "UGREEN", "Automotive"),
    ("Poetic Rugged Case for OnePlus 11, Shockproof TPU Bumper, Blue", "Poetic", "Cell Phones & Accessories"),
    ("Speck Presidio Clear Case for iPhone 12 Pro, Crystal Clear", "Speck", "Cell Phones & Accessories"),
    ("PopSockets Phone Grip with Expanding Kickstand, Rose Gold", "PopSockets", "Cell Phones & Accessories"),
]


@pytest.fixture(scope="module")
def records():
    rng = np.random.default_rng(0)
    return [ProductRecord(parent_asin=f"A{i:03d}", title=t, brand=b, main_category=c, rating_number=10 * (i + 1),
                          embedding=rng.standard_normal(768).astype(np.float32))
            for i, (t, b, c) in enumerate(TITLES)]


@pytest.fixture(scope="module")
def gold_items(records):
    boot = SilverAnnotationBootstrapper(config=PipelineConfig())
    return [{"parent_asin": r.parent_asin, "text": r.title, "brand_hint": r.brand, "category": r.main_category,
             "entities": [list(e) for e in boot.extract_spans(r.title, brand_hint=r.brand)]} for r in records]


@pytest.fixture(scope="module")
def tiny_model(gold_items, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gate_tiny")
    cfg = PipelineConfig(output_dir=tmp / "data", models_dir=tmp / "models", latest_model_dir=tmp / "models/latest")
    model, _ = EcommerceNERTrainer(cfg).train(gold_items, val_data=gold_items, n_epochs=4,
                                              output_dir=cfg.latest_model_dir, seed=0)
    return model


def _saturated_pairs(n=3000, seed=0):
    """Raw score saturated at 1.0 for every span; correctness depends on a feature."""
    from ecommerce_ner.calibration import SPAN_FEATURE_NAMES, SPAN_LABELS
    rng = np.random.default_rng(seed)
    feats = rng.uniform(0, 1, (n, len(SPAN_FEATURE_NAMES)))
    labels = rng.choice(SPAN_LABELS, n)
    feats[:, len(SPAN_FEATURE_NAMES) - len(SPAN_LABELS):] = [[float(lab == x) for x in SPAN_LABELS] for lab in labels]
    signal = feats[:, SPAN_FEATURE_NAMES.index("frac_digit")]
    correct = rng.uniform(0, 1, n) < 0.35 + 0.64 * signal ** 2
    return np.ones(n), labels, correct, feats


# --------------------------------------------------------------------------- calibration


def test_features_calibrator_beats_saturated_isotonic_and_roundtrips(tmp_path):
    from ecommerce_ner.calibration import ConfidenceCalibrator, calibrator_from_name, expected_calibration_error
    scores, labels, correct, feats = _saturated_pairs()
    fit, ev = slice(0, 2000), slice(2000, None)
    iso = calibrator_from_name("isotonic").fit(scores[fit], correct[fit], labels[fit])
    assert iso.tune_threshold(scores[ev], correct[ev], labels[ev], 0.9)["tau"] == 1.01  # one bucket: unreachable

    for kw in ({}, {"feature_model": "logreg"}, {"isotonic_on_top": True}):
        cal = ConfidenceCalibrator("features", **kw).fit(scores[fit], correct[fit], labels[fit], features=feats[fit],
                                                         groups=np.arange(2000) // 3)
        probs = cal.transform(scores[ev], labels[ev], features=feats[ev])
        th = cal.tune_threshold(scores[ev], correct[ev], labels[ev], 0.9, features=feats[ev])
        assert th["tau"] <= 1.0 and th["pass_rate"] > 0.05, kw
        assert correct[ev][probs >= th["tau"]].mean() >= 0.9
        assert expected_calibration_error(probs, correct[ev]) < 0.1  # logreg is misspecified here (quadratic signal)
        loaded = ConfidenceCalibrator.load(cal.save(tmp_path / f"cal_{len(kw)}_{list(kw)}.json"))
        assert loaded.name == "features" and loaded.needs_features
        assert np.allclose(loaded.transform(scores[ev], labels[ev], features=feats[ev]), probs)
    # Without features it falls back to its raw-score isotonic curve instead of failing.
    assert cal.transform(scores[:5], labels[:5]).shape == (5,)
    with pytest.raises(ValueError):
        ConfidenceCalibrator("features").fit(scores, correct, labels)


def test_exported_trees_match_sklearn():
    from sklearn.ensemble import GradientBoostingClassifier
    from ecommerce_ner.calibration import _FeatureModel
    _, labels, correct, feats = _saturated_pairs(1500, seed=1)
    X = _FeatureModel.design(feats, labels, {"BRAND": 0.8}, 0.6)
    fm = _FeatureModel._fit_base("gbm", X, correct, 60, 0, {"BRAND": 0.8}, 0.6)
    gb = GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.05, min_samples_leaf=30,
                                    subsample=0.8, random_state=0).fit(X, correct)
    assert np.allclose(fm.raw(X), gb.decision_function(X), atol=1e-9)


def test_threshold_and_precision_coverage_helpers():
    from ecommerce_ner.calibration import precision_coverage, threshold_for_precision
    rng = np.random.default_rng(3)
    probs = rng.uniform(0, 1, 800)
    correct = rng.uniform(0, 1, 800) < probs
    th = threshold_for_precision(probs, correct, 0.8, min_support=20)
    brute = next(t for t in np.unique(np.round(probs, 4))
                 if (probs >= t).sum() >= 20 and correct[probs >= t].mean() >= 0.8)
    assert th["tau"] == pytest.approx(brute)
    assert threshold_for_precision(probs, np.zeros(800, bool), 0.5)["tau"] == 1.01
    pc = precision_coverage(probs, correct, targets=(0.8,))
    assert 0 < pc["max_coverage"]["0.8"] < 1 and pc["curve"][-1]["coverage"] == 1.0
    assert pc["curve"][-1]["precision"] == pytest.approx(correct.mean(), abs=1e-4)


def test_span_features_and_calibrated_predictions(tiny_model, gold_items):
    from ecommerce_ner.calibration import SPAN_FEATURE_NAMES, calibrate_model, collect_pairs, compare_calibrators
    from ecommerce_ner.uncertainty import predict_with_confidence
    pairs = collect_pairs(tiny_model, gold_items, beam_width=2)
    n = pairs["scores"].size
    assert n > 0 and pairs["features"].shape == (n, len(SPAN_FEATURE_NAMES))
    assert pairs["doc_n_spans"].sum() == n and len(pairs["doc_missing"]) == len(gold_items)
    assert np.all(pairs["features"][:, SPAN_FEATURE_NAMES.index("beam_marginal")] == pairs["scores"])
    cal = calibrate_model(tiny_model, gold_items, gold_items, calibrator="features", beam_width=2)
    assert cal.name == "features" and cal.report["calibrator"] == "features"
    assert {"ece_calibrated", "threshold", "precision_coverage", "record_auto_rate"} <= set(cal.report)
    rows = predict_with_confidence(tiny_model, [g["text"] for g in gold_items[:4]], beam_width=2, calibrator=cal)
    assert all(0.0 <= e["calibrated_score"] <= 1.0 for _, ents, _, _ in rows for e in ents)
    study = compare_calibrators(pairs, pairs, n_splits=2, min_support=1)
    assert set(study["calibrators"]) >= {"isotonic", "per-label", "features"}
    assert study["calibrators"]["features"]["reachable_on_dev"] <= 2


# --------------------------------------------------------------------------- triage Judge budget


class _CountingJudge:
    def __init__(self):
        self.client = None
        self.seen = []

    def judge_batch(self, inputs, max_workers=1):
        from ecommerce_ner.judge import CORRECT, JudgeResult, SpanVerdict
        self.seen += [inp.parent_asin for inp in inputs]
        return [JudgeResult(text=inp.text, parent_asin=inp.parent_asin,
                            verdicts=[SpanVerdict(i, p["start_char"], p["end_char"], p["label"], p["text"],
                                                  verdict=CORRECT) for i, p in enumerate(inp.predictions)])
                for inp in inputs]


def test_triage_judge_budget_defers_most_confident_records(tiny_model, gold_items):
    from ecommerce_ner.kg import KnowledgeGraph
    from ecommerce_ner.triage import TriagePipeline
    recs = [{k: g[k] for k in ("parent_asin", "text", "brand_hint", "category")} for g in gold_items]
    judge, kg = _CountingJudge(), KnowledgeGraph()
    tp = TriagePipeline(tiny_model, tau=1.01, judge=judge, kg=kg, max_judge=3, beam_width=2)
    out = tp.run(recs)
    assert len(judge.seen) == 3 and out.stats["n_judged"] == 3
    assert out.stats["routes"]["deferred"] == out.stats["n_deferred"] == len(recs) - 3
    deferred = [it for it in out.items if it.route == "deferred"]
    judged = [it for it in out.items if it.judge is not None]
    min_conf = lambda it: min((tp.confidence(e) for e in it.predictions), default=0.0)
    assert max(map(min_conf, judged)) <= min(map(min_conf, deferred))  # least confident judged first
    assert all(it.judge is None for it in deferred) and not out.disagreement_pool
    ingested = {p["asin"] for p in kg.products.values()}
    assert not ingested & {it.record["parent_asin"] for it in deferred}  # deferred: nothing ingested
    # Deterministic: the same records are judged again.
    judge2 = _CountingJudge()
    TriagePipeline(tiny_model, tau=1.01, judge=judge2, max_judge=3, beam_width=2).run(recs)
    assert judge2.seen == judge.seen
    # No cap / no Judge: nothing deferred.
    assert TriagePipeline(tiny_model, tau=1.01, judge=None, max_judge=3, beam_width=2).run(recs).stats["n_deferred"] == 0


# --------------------------------------------------------------------------- closed loop


def test_closed_loop_calibrator_judge_cap_and_strat_test(tiny_model, records, gold_items, tmp_path):
    from ecommerce_ner.closed_loop import arm_config, run_closed_loop, run_upper_bound
    from ecommerce_ner.simulation import GoldData, start_model_dir
    cache = tmp_path / "cache"
    tiny_model.save(start_model_dir(cache, 0, 4))  # reuse as the cached start model
    data = GoldData(pool=gold_items[:8], dev=gold_items[8:10], test=gold_items[10:],
                    records={r.parent_asin: r for r in records})
    cfg = arm_config("A3", seed=0, n_seed=4, budget=1, n_rounds=2, ingest_batch=2, retrain_epochs=1,
                     beam_width=2, use_synthetic=False, max_judge_per_round=1, calibrator="features")
    assert cfg.replay_ratio == 0.8

    data.test_strat = None  # before the stratified set exists
    res = run_closed_loop(cfg, data, cache)
    assert res["final_strat_f"] is None and all(c["test_strat"] is None for c in res["curve"])

    data.test_strat = gold_items[9:]
    res = run_closed_loop(cfg, data, cache, out_path=tmp_path / "a3.json")
    curve = res["curve"]
    assert all(c["test_strat"]["n_docs"] == 3 for c in curve)
    assert res["final_strat_f"] == curve[-1]["test_strat"]["ents_f"]
    assert {"final_strat_macro_f", "final_strat_category_f_std"} <= set(res)
    for c in curve[1:]:
        assert c["calibration"]["calibrator"] == "features"
        assert c["triage"]["n_judged"] <= 1
        assert c["triage"]["routes"]["deferred"] == c["triage"]["n_deferred"]
    assert res["judge_calls"] <= 2 and res["config"]["max_judge_per_round"] == 1
    assert json.loads((tmp_path / "a3.json").read_text())["final_strat_f"] == res["final_strat_f"]

    ub = run_upper_bound(data, 0, epochs=1)
    assert ub["final_strat_f"] == ub["curve"][0]["test_strat"]["ents_f"]


# --------------------------------------------------------------------------- review fixes


def test_conservative_threshold_uses_wilson_lower_bound():
    from ecommerce_ner.calibration import threshold_for_precision, wilson_lower_bound
    rng = np.random.default_rng(4)
    probs = rng.uniform(0, 1, 600)
    correct = rng.uniform(0, 1, 600) < probs
    point = threshold_for_precision(probs, correct, 0.85, min_support=20)
    cons = threshold_for_precision(probs, correct, 0.85, min_support=20, z=1.0)
    assert point["z"] == 0.0 and point["precision_lb"] == point["precision"]
    assert cons["tau"] >= point["tau"] and cons["pass_rate"] <= point["pass_rate"]
    passed = probs >= cons["tau"]
    k, n = correct[passed].sum(), passed.sum()
    assert cons["precision_lb"] == pytest.approx(float(wilson_lower_bound(k, n, 1.0)), abs=1e-4)
    assert cons["precision_lb"] >= 0.85 and cons["precision"] > cons["precision_lb"]
    # Brute force: the smallest tau whose Wilson bound clears the target.
    brute = next(t for t in np.unique(np.round(probs, 4))
                 if (probs >= t).sum() >= 20 and wilson_lower_bound(correct[probs >= t].sum(), (probs >= t).sum(), 1.0)
                 >= 0.85)
    assert cons["tau"] == pytest.approx(brute)
    from ecommerce_ner.kg import wilson_interval
    assert wilson_lower_bound(np.array([90.0]), np.array([100.0]), 1.0)[0] == pytest.approx(
        wilson_interval(90, 100, 1.0)[0], abs=1e-6)


def test_isotonic_on_top_with_a_single_document_falls_back():
    from ecommerce_ner.calibration import ConfidenceCalibrator
    scores, labels, correct, feats = _saturated_pairs(200, seed=5)
    cal = ConfidenceCalibrator("features", isotonic_on_top=True).fit(
        scores, correct, labels, features=feats, groups=np.zeros(200, int))  # one document
    assert cal.feature_model.iso is None
    assert cal.transform(scores, labels, features=feats).shape == (200,)


def test_old_format_calibration_json_loads():
    from ecommerce_ner.calibration import ConfidenceCalibrator
    old = {"method": "isotonic", "per_label": True, "min_label_pairs": 50,
           "global": {"method": "isotonic", "x": [0.0, 0.5, 1.0], "y": [0.1, 0.5, 0.8], "a": 1.0, "b": 0.0},
           "labels": {"BRAND": {"method": "isotonic", "x": [0.0, 1.0], "y": [0.2, 0.9], "a": 1.0, "b": 0.0}},
           "report": {"threshold": {"tau": 0.74}}}
    cal = ConfidenceCalibrator.from_dict(json.loads(json.dumps(old)))
    assert cal.name == "per-label" and cal.feature_model is None and not cal.needs_features
    out = cal.transform([0.5, 1.0, 0.25], ["BRAND", "COLOR_ATTR", "MATERIAL"])
    assert out == pytest.approx([0.55, 0.8, 0.3])


@pytest.mark.parametrize("requeue", [False, True])
def test_closed_loop_deferred_records_requeue_to_tail(tiny_model, records, gold_items, tmp_path, monkeypatch, requeue):
    from ecommerce_ner.closed_loop import arm_config, run_closed_loop
    from ecommerce_ner.simulation import GoldData, start_model_dir
    from ecommerce_ner.triage import TriagePipeline
    cache = tmp_path / "cache"
    tiny_model.save(start_model_dir(cache, 0, 2))
    data = GoldData(pool=gold_items[:8], dev=gold_items[8:10], test=gold_items[10:],
                    records={r.parent_asin: r for r in records})
    rounds = []  # per round: [(asin, route)] in batch order
    orig = TriagePipeline.run

    def spy(self, recs, *a, **kw):
        out = orig(self, recs, *a, **kw)
        rounds.append([(it.record["parent_asin"], it.route) for it in out.items])
        return out

    monkeypatch.setattr(TriagePipeline, "run", spy)
    # target precision > 1: tau = 1.01, every record is uncertain -> Judge (1 per round) or deferred.
    cfg = arm_config("A3", seed=0, n_seed=2, budget=1, n_rounds=3, ingest_batch=3, retrain_epochs=1,
                     beam_width=2, use_synthetic=False, max_judge_per_round=1, target_precision=2.0,
                     calibrator="isotonic", requeue_deferred=requeue)
    res = run_closed_loop(cfg, data, cache)
    assert cfg.requeue_deferred is requeue and res["config"]["requeue_deferred"] is requeue
    assert len(rounds[0]) == 3 and sum(r == "deferred" for _, r in rounds[0]) >= 1
    round1_asins = [a for a, _ in rounds[0]]
    # Round 2 is always fresh records (deferred go to the tail, never the head).
    assert not set(a for a, _ in rounds[1]) & set(round1_asins)
    deferred1 = [a for a, r in rounds[0] if r == "deferred"]
    if requeue:
        # Round 3: the fresh queue is drained, so round 1's deferred (unreviewed) records come back first.
        assert len(rounds) == 3
        back = [a for a, _ in rounds[2]]
        assert back and set(back[: len(set(back) & set(deferred1))]) <= set(deferred1)
        assert set(back) & set(deferred1)
    else:
        assert len(rounds) == 2  # pool exhausted; deferred records are dropped
    # A record is ingested / judged at most once across rounds.
    done = [a for rnd in rounds for a, r in rnd if r != "deferred"]
    assert len(done) == len(set(done))
    assert res["deferred_unique"] <= res["deferred_total"]
    assert res["deferred_total"] == sum(c["deferred"] for c in res["curve"][1:])
