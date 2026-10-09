"""Tests for the study infrastructure: new AL samplers, doubt scoring, strata /
Neyman allocation, calibration, detailed evaluation, the simulated-annotator
harness, triage, the scheduler, statistics and agreement."""

import json
from pathlib import Path

import numpy as np
import pytest

from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import EntityTaxonomy, PipelineConfig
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
    items = []
    for r in records:
        ents = boot.extract_spans(r.title, brand_hint=r.brand)
        items.append({"parent_asin": r.parent_asin, "text": r.title, "brand_hint": r.brand,
                      "category": r.main_category, "entities": [list(e) for e in ents]})
    return items


@pytest.fixture(scope="module")
def tiny_model(gold_items, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tiny")
    cfg = PipelineConfig(output_dir=tmp / "data", models_dir=tmp / "models", latest_model_dir=tmp / "models/latest")
    model, _ = EcommerceNERTrainer(cfg).train(gold_items, val_data=gold_items, n_epochs=3,
                                              output_dir=cfg.latest_model_dir)
    return model


# --------------------------------------------------------------------------- strata / Neyman


def test_neyman_allocation_is_proportional_capped_and_exact():
    from ecommerce_ner.strata import neyman_allocation
    alloc = neyman_allocation({"a": 100, "b": 100, "c": 100}, {"a": 0.5, "b": 0.25, "c": 0.25}, 40)
    assert sum(alloc.values()) == 40
    assert alloc == {"a": 20, "b": 10, "c": 10}
    # Cap at N_h and redistribute; floor of one per stratum.
    alloc = neyman_allocation({"a": 3, "b": 100, "c": 100}, {"a": 10.0, "b": 0.1, "c": 0.1}, 30)
    assert alloc["a"] == 3 and sum(alloc.values()) == 30 and min(alloc.values()) >= 1
    # Budget smaller than the number of strata: the heaviest strata get one each.
    alloc = neyman_allocation({"a": 5, "b": 5, "c": 5}, {"a": 0.1, "b": 0.9, "c": 0.5}, 2)
    assert alloc == {"a": 0, "b": 1, "c": 1}


def test_strata_and_spreads():
    from ecommerce_ner.strata import build_strata, demand_score, stratum_spreads
    strata = build_strata(["X"] * 5 + ["Y"] * 2 + [""], min_size=3)
    assert strata == ["X"] * 5 + ["Other"] * 3
    sp = stratum_spreads(["X", "X", "Y"], [0.5, 0.5, 0.0])
    assert sp["X"] == pytest.approx(0.5) and sp["Y"] == 0.0
    assert demand_score(0, "X") == 0.0 and demand_score(99, "X", {"X": 2.0}) == pytest.approx(2 * np.log(100))


# --------------------------------------------------------------------------- doubt scoring


def test_doubt_score_and_features(tiny_model, records):
    from ecommerce_ner.uncertainty import FEATURE_NAMES, doubt_score, score_texts
    assert doubt_score(0.5, 0.5, 0, 0, 2) == 0.95
    assert doubt_score(0.5, 0.5, 3, 2, 2) > doubt_score(0.5, 0.5, 3, 0, 2)
    feats = score_texts(tiny_model, [r.title for r in records], beam_width=4)
    assert len(feats) == len(records)
    for f in feats:
        assert 0.0 <= f.doubt <= 1.0 and 0.0 <= f.coverage <= 1.0 and 0.0 <= f.margin <= 1.0
        assert f.vector().shape == (len(FEATURE_NAMES),)
        assert set(f.missing) <= {"BRAND", "PRODUCT_TYPE"}
        found = {e["label"] for e in f.entities}
        assert all(lab not in found for lab in f.missing)


# --------------------------------------------------------------------------- samplers


@pytest.mark.parametrize("strategy", ["random", "uncertainty", "uncertainty-cluster", "coreset", "neyman",
                                      "ltr", "badge-kmeanspp"])
def test_new_strategies_return_distinct_candidates(strategy, tiny_model, records):
    from ecommerce_ner.al_strategies import sample_candidates
    kw = {"labeled_embeddings": np.stack([records[0].embedding])} if strategy == "coreset" else {}
    cands = sample_candidates(strategy, tiny_model, records, 4, random_state=1, top_factor=2, **kw)
    assert len(cands) == 4
    assert len({c.parent_asin for c in cands}) == 4
    if strategy == "coreset":
        assert records[0].parent_asin not in {c.parent_asin for c in cands[:1]}


def test_kmeanspp_seeding_starts_at_largest_norm():
    from ecommerce_ner.al_strategies import kmeanspp_seeding
    X = np.array([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [0.0, 3.0]])
    chosen = kmeanspp_seeding(X, 3, np.random.default_rng(0))
    assert chosen[0] == 2 and len(set(chosen)) == 3


def test_ltr_sampler_top_k_feedback_and_state_roundtrip(tiny_model, records, tmp_path):
    from ecommerce_ner.al_strategies import OnlineLTRSampler, count_corrections
    ltr = OnlineLTRSampler(tiny_model, surrogate="svm", slate_size=4, n_pca=2, eta0=0.5, random_state=0)
    cands = ltr.sample(records, 4)
    assert len(ltr._pending) == 2 and all(len(a) == 2 for _, _, a in ltr._pending)
    with pytest.raises(RuntimeError):
        ltr.sample(records, 2)  # feedback still pending
    path = ltr.save(tmp_path / "ltr.json")
    restored = OnlineLTRSampler.load(path, tiny_model)
    assert restored.pending_asins == ltr.pending_asins
    rel = {c.parent_asin: 1.0 + i for i, c in enumerate(cands)}
    assert restored.feedback(rel) == 2
    assert restored.n_feedback_rounds == 2 and not restored._pending
    # A round whose items were not all labelled is dropped, not partially revealed.
    ltr2 = OnlineLTRSampler(tiny_model, surrogate="squared", slate_size=3, n_pca=0, random_state=0)
    c2 = ltr2.sample(records, 2)
    assert ltr2.feedback({c2[0].parent_asin: 1.0}) == 1
    assert count_corrections([[0, 5, "BRAND"]], [[0, 5, "BRAND"], [6, 9, "COLOR_ATTR"]]) == 1
    assert count_corrections([{"start_char": 0, "end_char": 5, "label": "BRAND"}], [[0, 5, "MATERIAL"]]) == 2


# --------------------------------------------------------------------------- calibration / evaluation


def test_calibrator_is_monotone_improves_ece_and_roundtrips(tmp_path):
    from ecommerce_ner.calibration import ConfidenceCalibrator, expected_calibration_error
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 4000)
    correct = rng.uniform(0, 1, 4000) < raw ** 3  # raw score is badly over-confident
    cal = ConfidenceCalibrator("isotonic").fit(raw[:2000], correct[:2000])
    probs = cal.transform(raw[2000:])
    assert np.all(np.diff(cal.transform(np.linspace(0, 1, 50))) >= -1e-12)
    assert expected_calibration_error(probs, correct[2000:]) < expected_calibration_error(raw[2000:], correct[2000:])
    th = cal.tune_threshold(raw[2000:], correct[2000:], target_precision=0.8)
    passed = probs >= th["tau"]
    assert correct[2000:][passed].mean() >= 0.8
    loaded = ConfidenceCalibrator.load(cal.save(tmp_path / "cal.json"))
    assert np.allclose(loaded.transform(raw[:10]), cal.transform(raw[:10]))
    platt = ConfidenceCalibrator("platt").fit(raw, correct)
    assert platt.transform([0.9])[0] > platt.transform([0.1])[0]


def test_evaluate_detailed_and_gold_alignment(tiny_model, gold_items):
    from ecommerce_ner.calibration import gold_spans_for
    from ecommerce_ner.evaluation import evaluate_detailed
    # A span inside one token is expanded to the token, like the trainer does.
    assert gold_spans_for(tiny_model.nlp, "Case iPhone14", [[4, 10, "COMPATIBLE_DEVICE"]]) == {(5, 13, "COMPATIBLE_DEVICE")}
    m = evaluate_detailed(tiny_model, gold_items, min_category_docs=1)
    assert set(m["per_label"]) == set(EntityTaxonomy().all_labels)
    assert 0.0 <= m["macro_f"] <= 1.0 and m["n_docs"] == len(gold_items)
    assert sum(v["n_docs"] for v in m["per_category"].values()) == len(gold_items)
    assert m["demand_weighted_f"] == m["ents_f"]  # no demand map -> unweighted


def test_docbin_conversion_drops_skipped(tmp_path):
    import spacy
    from spacy.tokens import DocBin
    from ecommerce_ner.active_learning import annotations_to_docbin, filter_trainable
    anns = [{"text": "Spigen Case", "entities": [[0, 6, "BRAND"]], "action": "approved"},
            {"text": "Anker Cable", "entities": [[0, 5, "BRAND"]], "action": "skipped"},
            {"text": "ESR Stand", "entities": [[0, 3, "BRAND"]]}]
    assert [a["text"] for a in filter_trainable(anns)] == ["Spigen Case", "ESR Stand"]
    out = annotations_to_docbin(anns, tmp_path / "x.spacy")
    assert len(DocBin().from_disk(out)) == 2
    assert len(DocBin().from_disk(annotations_to_docbin(anns, tmp_path / "y.spacy", actions=None))) == 3
    with pytest.raises(ValueError):
        annotations_to_docbin([anns[1]], tmp_path / "z.spacy")


# --------------------------------------------------------------------------- harness


def test_gold_oracle_and_simulation_run(records, gold_items, tmp_path):
    from ecommerce_ner.embeddings import ActiveLearningCandidate
    from ecommerce_ner.simulation import GoldData, GoldOracle, SimulationConfig, run_simulation
    oracle = GoldOracle(gold_items)
    g = gold_items[0]
    c = ActiveLearningCandidate(g["parent_asin"], g["text"], "", "", 0, 0, 0, [list(e) for e in g["entities"]])
    ann = oracle.label([c])[0]
    assert ann["action"] == "approved" and ann["corrections"] == 0 and oracle.labels_spent == 1

    data = GoldData(pool=gold_items[:10], dev=gold_items[10:], test=gold_items[10:],
                    records={r.parent_asin: r for r in records})
    cfg = SimulationConfig(strategy="uncertainty", seed=0, n_seed=4, budget=2, n_rounds=2, start_epochs=1,
                           retrain_epochs=1, beam_width=2)
    res = run_simulation(cfg, data, tmp_path / "cache", tmp_path / "out.json")
    assert [c["labels"] for c in res["curve"]] == [4, 6, 8]
    assert res["labels_spent"] == 4
    picked = [a for c in res["curve"][1:] for a in c["selected"]["asins"]]
    assert len(set(picked)) == 4 and not set(picked) & {g["parent_asin"] for g in data.test}
    assert json.loads((tmp_path / "out.json").read_text())["arm"] == "uncertainty"
    # Seeded training: an identical run reproduces the learning curve exactly.
    again = run_simulation(cfg, data, tmp_path / "cache", None)
    assert [c["test"]["ents_f"] for c in again["curve"]] == [c["test"]["ents_f"] for c in res["curve"]]
    assert [c["dev_f"] for c in again["curve"]] == [c["dev_f"] for c in res["curve"]]


# --------------------------------------------------------------------------- triage / closed loop


class _StubJudge:
    """Agrees with everything except titles containing 'Anker'."""

    def __init__(self):
        self.client = None
        self.calls = 0

    def judge_batch(self, inputs, max_workers=1):
        from ecommerce_ner.judge import CORRECT, NOT_ENTITY, JudgeResult, SpanVerdict
        self.calls += len(inputs)
        out = []
        for inp in inputs:
            bad = "Anker" in inp.text
            vs = [SpanVerdict(i, p["start_char"], p["end_char"], p["label"], p["text"],
                              verdict=NOT_ENTITY if bad else CORRECT) for i, p in enumerate(inp.predictions)]
            out.append(JudgeResult(text=inp.text, verdicts=vs, parent_asin=inp.parent_asin,
                                   error="boom" if bad and not vs else None))
        return out


def test_triage_routes_and_review_batch(tiny_model, gold_items):
    from ecommerce_ner.kg import KnowledgeGraph
    from ecommerce_ner.triage import TriagePipeline, select_review_batch
    recs = [{k: g[k] for k in ("parent_asin", "text", "brand_hint", "category")} for g in gold_items]
    # tau above every score: everything goes to the Judge.
    judge = _StubJudge()
    kg = KnowledgeGraph()
    out = TriagePipeline(tiny_model, tau=1.01, judge=judge, kg=kg, audit_rate=1.0).run(recs)
    assert judge.calls == len(recs) and out.stats["routes"]["auto"] == 0
    disputed = {it.record["parent_asin"] for it in out.disagreement_pool}
    assert any("Anker" in g["text"] for g in gold_items if g["parent_asin"] in disputed)
    assert all(it.judge is not None for it in out.items)
    # Judge-verified spans go into the KG with the judge route.
    routes = kg.stats().get("edges_by_route", {})
    assert out.stats["triples_added"]["judge"] == 0 or routes
    # No Judge: every uncertain record is disputed.
    out2 = TriagePipeline(tiny_model, tau=1.01, judge=None).run(recs)
    assert len(out2.disagreement_pool) == len(recs)
    batch = select_review_batch(out2.disagreement_pool, 5)
    assert len(batch) == 5 and len({id(b) for b in batch}) == 5
    row = out.items[0].queue_row()
    assert "judge" in row and "model_predictions" in row


def test_simulated_judge_perfect_recall_flags_every_error(tiny_model, gold_items):
    from ecommerce_ner.calibration import gold_spans_for
    from ecommerce_ner.closed_loop import SimulatedJudge
    from ecommerce_ner.judge import JudgeInput
    g = gold_items[0]
    wrong = {"text": g["text"][:6], "label": "MATERIAL", "start_char": 0, "end_char": 6, "score": 0.5}
    judge = SimulatedJudge(gold_items, tiny_model.nlp, recall=1.0, false_flag_rate=0.0, missing_recall=1.0)
    res = judge.judge_batch([JudgeInput(g["text"], [wrong], parent_asin=g["parent_asin"])])[0]
    assert res.verdicts[0].flagged and not res.agrees
    gold = gold_spans_for(tiny_model.nlp, g["text"], g["entities"])
    assert {m.span for m in res.missing} <= gold


# --------------------------------------------------------------------------- scheduler


def test_scheduler_samples_waits_cycles_and_stops(tmp_path):
    from ecommerce_ner.active_learning import CycleResult
    from ecommerce_ner.scheduler import CycleScheduler, StoppingCriteria

    class FakeOrchestrator:
        def __init__(self):
            self.config = PipelineConfig(output_dir=tmp_path)
            self.calls = []

        def run_cycle(self, annotations=None, **kw):
            self.calls.append(annotations)
            (tmp_path / "active_learning_queue.json").write_text("[]")
            return CycleResult(len(self.calls), "v" if annotations else "pending", len(annotations or []), 0,
                               0.5, 0.49, -0.01, False, "q", "d")

    orch = FakeOrchestrator()
    ann_path = tmp_path / "human_annotations.json"
    sched = CycleScheduler(orch, annotations_path=ann_path, criteria=StoppingCriteria(patience=1),
                           min_new_annotations=2)
    assert sched.tick()["action"] == "sampled"
    assert sched.tick()["action"] == "waiting"
    ann_path.write_text(json.dumps([
        {"text": "a", "entities": [], "action": "approved", "timestamp": 1.0},
        {"text": "b", "entities": [], "action": "skipped", "timestamp": 2.0},
        {"text": "c", "entities": [], "action": "corrected", "timestamp": 3.0}]))
    out = sched.tick()
    assert out["action"] == "cycle" and len(orch.calls[-1]) == 2  # skipped item not trained on
    assert sched.state.watermark == 3.0 and sched.state.no_swap_streak == 1
    assert sched.tick()["action"] == "stopped"  # patience=1 without a swap
    # State persists across scheduler instances (cron).
    again = CycleScheduler(orch, annotations_path=ann_path, criteria=StoppingCriteria(patience=1))
    assert again.state.cycles == 1 and again.tick()["action"] == "stopped"


# --------------------------------------------------------------------------- stats / agreement / taxonomy


def test_study_stats_summary_and_wilcoxon():
    from ecommerce_ner.study_stats import markdown_table, mean_ci, paired_wilcoxon, summarize
    mean, half, sd = mean_ci([1.0, 2.0, 3.0])
    assert mean == 2.0 and half > 0 and sd == 1.0
    w = paired_wilcoxon([0.8, 0.82, 0.81, 0.83, 0.85, 0.84], [0.7, 0.71, 0.72, 0.7, 0.73, 0.72])
    assert w["mean_diff"] > 0 and w["p_value"] < 0.05

    def run(arm, seed, f):
        test = {"ents_f": f, "macro_f": f, "category_f_std": 0.1, "demand_weighted_f": f}
        return {"arm": arm, "config": {"seed": seed, "replay_ratio": 0.25, "budget": 50},
                "curve": [{"labels": 100, "test": test}], "final_test_f": f, "auc_f": f, "final_macro_f": f,
                "final_category_f_std": 0.1, "wall_time_s": 1.0}
    runs = [run("random", s, 0.7 + s / 100) for s in range(6)] + [run("x", s, 0.8 + s / 100) for s in range(6)]
    rows = summarize(runs)
    x = next(r for r in rows if r["arm"] == "x")
    assert x["vs_random_auc_f"]["mean_diff"] == pytest.approx(0.1)
    assert "| x |" in markdown_table(rows)


def test_agreement_metrics_and_sample(tmp_path, gold_items):
    from ecommerce_ner.agreement import export_double_label_sample, span_agreement
    same = span_agreement(gold_items, gold_items)
    assert same["span_f1"] == 1.0 and same["token_kappa"] == 1.0 and same["exact_doc"] == 1.0
    other = [dict(g, entities=g["entities"][1:]) for g in gold_items]
    diff = span_agreement(gold_items, other)
    assert diff["span_f1"] < 1.0 and diff["token_kappa"] < 1.0
    out = export_double_label_sample(gold_items, tmp_path / "q.json", n=6)
    queue = json.loads(out.read_text())
    assert len(queue) == 6 and all(q["model_predictions"] == [] for q in queue)


def test_extended_taxonomy_tech_spec_is_opt_in():
    text = "Anker Power Bank 24000mAh 20W Charger, IP68"
    base = SilverAnnotationBootstrapper(PipelineConfig()).extract_spans(text)
    ext = SilverAnnotationBootstrapper(PipelineConfig(taxonomy=EntityTaxonomy(extended=True))).extract_spans(text)
    assert all(lab != "TECH_SPEC" for _, _, lab in base)
    assert {text[s:e] for s, e, lab in ext if lab == "TECH_SPEC"} == {"24000mAh", "20W", "IP68"}
    assert EntityTaxonomy().all_labels == EntityTaxonomy().base_labels
    assert EntityTaxonomy(extended=True).all_labels[-1] == "TECH_SPEC"


def test_orchestrator_gates_on_gold_when_present(tmp_path):
    from ecommerce_ner.active_learning import ActiveLearningOrchestrator
    cfg = PipelineConfig(output_dir=tmp_path / "d", models_dir=tmp_path / "m", latest_model_dir=tmp_path / "m/l")
    orch = ActiveLearningOrchestrator(cfg)
    assert orch.default_gate_path().name == "test.spacy" and orch.default_val_path() is None
    (cfg.output_dir / "gold").mkdir(parents=True)
    (cfg.output_dir / "gold" / "gold_test.spacy").write_bytes(b"")
    (cfg.output_dir / "gold" / "gold_dev.spacy").write_bytes(b"")
    assert orch.default_gate_path().name == "gold_test.spacy"
    assert orch.default_val_path().name == "gold_dev.spacy"


def test_orchestrator_ltr_cycle_feeds_back_corrections(tiny_model, records, gold_items, tmp_path):
    from ecommerce_ner.active_learning import ActiveLearningOrchestrator
    cfg = PipelineConfig(output_dir=tmp_path / "d", models_dir=tmp_path / "m", latest_model_dir=tmp_path / "m/latest",
                         retrain_epochs=1)
    tiny_model.save(cfg.latest_model_dir)
    orch = ActiveLearningOrchestrator(cfg)
    first = orch.run_cycle(n_samples=4, strategy="ltr", records=records, strategy_kwargs={"text_field": "title"})
    assert first.version == "pending" and orch.ltr_state_path().exists()
    queue = json.loads(Path(first.queue_path).read_text())
    by_asin = {g["parent_asin"]: g for g in gold_items}
    anns = [dict(by_asin[q["parent_asin"]], action="corrected") for q in queue]
    second = orch.run_cycle(n_samples=4, strategy="ltr", records=records, annotations=anns, n_epochs=1)
    assert second.ltr_feedback_rounds >= 1 and second.strategy == "ltr"
    state = json.loads(orch.ltr_state_path().read_text())
    assert state["n_feedback_rounds"] == second.ltr_feedback_rounds and state["pending"]
