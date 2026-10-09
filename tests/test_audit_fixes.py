"""Regression tests for defects found by the Oct 2026 audit of the study code."""

import numpy as np


def _replay_batches(n_batches=8, rounds=50, slate=20, d=6, seed=0):
    """Drive OnlineLTRSampler's delayed-feedback replay on a synthetic linear task."""
    from ecommerce_ner.al_strategies import OnlineLTRSampler

    from ecommerce_ner.config import PipelineConfig
    from ecommerce_ner.model import EcommerceNERModel

    rng = np.random.default_rng(seed)
    blank = EcommerceNERModel.create_blank(PipelineConfig())  # only the replay is exercised
    ltr = OnlineLTRSampler(blank, surrogate="squared", n_pca=0, random_state=seed)
    ltr.ranker = ltr._make_ranker(d)
    w_true = np.zeros(d)
    w_true[1] = 2.0
    biases, picked = [], []
    for b in range(n_batches):
        rel = {}
        for r in range(rounds):
            X = np.hstack([np.ones((slate, 1)), rng.uniform(size=(slate, d - 1))])
            sigma = ltr.ranker.rank(X)
            pending, ltr.ranker._pending = ltr.ranker._pending, None
            asin = f"b{b}r{r}"
            ltr._pending.append((pending, ltr.ranker.t, [asin]))
            rel[asin] = float(np.clip(X[sigma[0]] @ w_true, 0, 3))
        picked.append(np.mean(list(rel.values())))
        ltr.feedback(rel)
        biases.append(ltr.ranker.w[0])
    return np.array(biases), np.array(picked), ltr


def test_ltr_delayed_feedback_does_not_oscillate():
    biases, picked, ltr = _replay_batches()
    # Stale-score replay flipped the sign of the bias weight every AL round and
    # pinned |w| near the projection radius. Gradients at the current w do not.
    flips = np.sum(np.sign(biases[1:]) != np.sign(biases[:-1]))
    assert flips <= 1
    assert np.linalg.norm(ltr.ranker.w) < 0.5 * ltr.radius
    # The learned direction is the informative feature, so later batches pick
    # at least as relevant items as the first one.
    assert ltr.ranker.w[1] > 0
    assert picked[-3:].mean() >= picked[0] - 1e-9


def test_gold_oracle_counts_corrections_against_token_snapped_gold():
    from ecommerce_ner.calibration import gold_spans_for
    from ecommerce_ner.embeddings import ActiveLearningCandidate
    from ecommerce_ner.simulation import GoldOracle

    # Gold boundaries inside one token ("5,Series" is one en tokenizer token here).
    text = "Band for iWatch Series 5,Series 6"
    gold = [[9, 24, "COMPATIBLE_DEVICE"], [25, 33, "COMPATIBLE_DEVICE"]]
    oracle = GoldOracle([{"parent_asin": "A1", "text": text, "entities": gold}])
    best = [list(s) for s in gold_spans_for(oracle.nlp, text, gold)]
    assert best != gold  # raw gold is not expressible in tokens
    cand = ActiveLearningCandidate("A1", text, "", "", 0, 0, 0, best)
    ann = oracle.label([cand])[0]
    # The best token-level prediction needs no correction, and the raw gold is still returned.
    assert ann["corrections"] == 0 and ann["action"] == "approved"
    assert ann["entities"] == gold


def _triage_item(route, preds, verdicts=None):
    from ecommerce_ner.judge import JudgeResult, SpanVerdict
    from ecommerce_ner.triage import TriageItem

    judge = None
    if verdicts is not None:
        judge = JudgeResult(text="t", verdicts=[SpanVerdict(i, p["start_char"], p["end_char"], p["label"], p["text"], v)
                                                for i, (p, v) in enumerate(zip(preds, verdicts))])
    return TriageItem({"parent_asin": "A", "text": "t"}, preds, route, judge=judge)


def test_no_bypass_ablation_never_auto_ingests_and_flagged_spans_stay_out():
    from ecommerce_ner.judge import CORRECT, NOT_ENTITY
    from ecommerce_ner.triage import TriagePipeline

    hi = {"start_char": 0, "end_char": 4, "label": "BRAND", "text": "Acme", "score": 0.99}
    lo = {"start_char": 5, "end_char": 9, "label": "PRODUCT_TYPE", "text": "case", "score": 0.30}
    with_bypass = TriagePipeline(None, tau=0.9)
    no_bypass = TriagePipeline(None, tau=0.9, bypass=False)

    agreed = _triage_item("judge_agreed", [hi, lo], [CORRECT, CORRECT])
    assert with_bypass.kg_spans(agreed) == {"auto": [hi], "judge": [lo]}
    assert no_bypass.kg_spans(agreed) == {"judge": [hi, lo]}

    # A confident span the Judge calls not_entity is not ingested.
    disputed = _triage_item("disputed", [hi, lo], [NOT_ENTITY, CORRECT])
    assert with_bypass.kg_spans(disputed) == {"auto": []}
    assert no_bypass.kg_spans(disputed) == {}

    assert no_bypass.kg_spans(_triage_item("deferred", [hi])) == {}
    assert with_bypass.kg_spans(_triage_item("auto", [hi, lo])) == {"auto": [hi, lo]}


def test_agreement_labels_are_never_trainable():
    from ecommerce_ner.active_learning import filter_trainable

    items = [{"text": "a", "entities": [], "action": "approved"},
             {"text": "b", "entities": [], "action": "approved", "purpose": "double_label_agreement"},
             {"text": "c", "entities": [], "action": "skipped"}]
    assert [a["text"] for a in filter_trainable(items)] == ["a"]
    assert [a["text"] for a in filter_trainable(items, actions=None)] == ["a", "c"]


def test_agreement_sample_defaults_to_train_split():
    from unittest import mock

    from ecommerce_ner import cli

    captured = {}
    with mock.patch("sys.argv", ["ecommerce-ner", "agreement-sample"]), \
            mock.patch.object(cli, "cmd_agreement_sample", side_effect=lambda a: captured.update(split=a.split)):
        cli.main()
    assert captured.get("split") == "train"


def test_judge_align_mentions_rejects_mid_word_matches():
    from ecommerce_ner.llm_guidelines import align_mentions

    spans, unaligned = align_mentions("Galaxy Watch 42mm Coverage Band",
                                      [{"text": "Galaxy Watch 4", "label": "COMPATIBLE_DEVICE"},
                                       {"text": "Cover", "label": "PRODUCT_TYPE"},
                                       {"text": "Band", "label": "PRODUCT_TYPE"}])
    assert [tuple(s)[:2] for s in spans] == [(27, 31)]
    assert [m["text"] for m in unaligned] == ["Galaxy Watch 4", "Cover"]
