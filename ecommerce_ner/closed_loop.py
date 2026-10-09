"""Whole-system simulation of the Judge-gated closed loop (study Level 3).

Arms (research plan, Level 3):

    A0          random sampling + retraining           -> simulation.run_simulation
    A1          current pipeline, best Level-2 sampler -> simulation.run_simulation
    A2          current pipeline, online-LTR sampler   -> simulation.run_simulation
    A3          full Judge-gated architecture, Neyman sampler  -> run_closed_loop
    A3-LTR      A3 with online LTR ranking the review pool     -> run_closed_loop
    ablations   A3 minus one of: judge, synthetic, stratification,
                prioritisation, confidence bypass              -> run_closed_loop
    upper bound every pool item labelled                       -> run_upper_bound

One A3 round:

    1 ingest     the next ``ingest_batch`` unprocessed pool records, highest
                 demand first (``prioritise``) or at random
    2 NER + gate calibrate on gold dev (half fit / half tune tau so that the
                 Wilson lower bound, ``gate_z`` SEs, of the held-out precision
                 reaches ``target_precision``) with ``cfg.calibrator`` (isotonic |
                 per-label | features; default features, the only one that
                 reaches 0.9 precision at ~100 labels -- see
                 data_processed/experiments/gate/gate_study.md), then triage
                 (``triage.TriagePipeline``): confident -> KG, uncertain -> Judge
    3 Judge      agrees -> KG (judge_verified); disagrees -> review pool.
                 ``max_judge_per_round`` caps the Judge calls: the least
                 confident records are judged, the rest are deferred (not
                 judged, not ingested). With ``requeue_deferred`` (off by
                 default) unreviewed deferred records are appended to the TAIL
                 of the ingest queue, so fresh high-demand records are not
                 starved; they come back once the queue drains
    4 review     B items from the review pool (Neyman-stratified, or LTR),
                 labelled by the gold oracle; a shortfall is filled with the
                 batch's most uncertain unreviewed items
    5 retrain    human labels + validated synthetic items aimed at rare labels
                 (curated: dedupe, share cap, provenance) + replay; the new
                 model is kept only if gold-dev F1 does not drop

Metrics per round: gold-test F1 (detailed; also on the stratified test set
``data.test_strat`` when the GoldData has one), human labels, LLM tokens/cost,
precision of auto-ingested and Judge-verified KG spans (the pool is
gold-labelled, so the audit is exact), Judge error-detection P/R.

``SimulatedJudge`` answers from gold labels with configurable recall / false
flag rate. It LEAKS gold by construction, so it is only for exercising the
harness and what-if analysis of Judge quality -- a reported A3 result needs a
real LLM Judge (``OpenAICompatibleClient``), and results carry
``judge_kind`` so the two cannot be confused.
"""

import dataclasses
import json
import logging
import random
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ecommerce_ner.calibration import DEFAULT_CALIBRATOR, DEFAULT_GATE_Z, calibrate_model, gold_spans_for
from ecommerce_ner.evaluation import evaluate_detailed
from ecommerce_ner.simulation import (GoldData, GoldOracle, _cleanup_models, _config, _learning_curve_auc,
                                      _save_current, seed_set, start_model_dir, train_start_model)
from ecommerce_ner.strata import demand_score

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Simulated Judge (gold-backed; harness testing / what-if analysis only)
# ---------------------------------------------------------------------------


class SimulatedJudge:
    """A Judge that answers from gold with noise. NOT a valid A3 Judge (leaks gold).

    Each wrong NER span is flagged with probability ``recall`` (with the gold
    fix when one overlaps); each correct span is falsely flagged with
    probability ``false_flag_rate``; each missed gold span is reported
    missing with probability ``missing_recall``.
    """

    kind = "simulated"

    def __init__(self, gold_items: Sequence[Dict[str, Any]], nlp, recall: float = 0.7,
                 false_flag_rate: float = 0.1, missing_recall: float = 0.5, random_state: int = 0):
        self.gold = {g["parent_asin"]: g for g in gold_items}
        self.nlp = nlp
        self.recall, self.false_flag_rate, self.missing_recall = recall, false_flag_rate, missing_recall
        self.rng = random.Random(random_state)
        self.client = None

    def judge_batch(self, inputs, max_workers: int = 1):
        from ecommerce_ner.judge import (CORRECT, NOT_ENTITY, WRONG_BOUNDARY, WRONG_LABEL, JudgeResult,
                                         MissingEntity, SpanVerdict)
        out = []
        for inp in inputs:
            g = self.gold.get(inp.parent_asin)
            gold = gold_spans_for(self.nlp, inp.text, g["entities"]) if g else set()
            verdicts, pred_spans = [], []
            for i, p in enumerate(inp.predictions):
                s, e, lab = p["start_char"], p["end_char"], p["label"]
                pred_spans.append((s, e, lab))
                v = SpanVerdict(i, s, e, lab, inp.text[s:e], verdict=CORRECT, score=p.get("score"))
                if (s, e, lab) in gold:
                    if self.rng.random() < self.false_flag_rate:
                        v.verdict = NOT_ENTITY
                elif self.rng.random() < self.recall:
                    overlap = [gs for gs in gold if gs[0] < e and s < gs[1]]
                    if not overlap:
                        v.verdict = NOT_ENTITY
                    elif (overlap[0][0], overlap[0][1]) == (s, e):
                        v.verdict, v.suggested_label = WRONG_LABEL, overlap[0][2]
                    else:
                        v.verdict = WRONG_BOUNDARY
                        v.suggested_start, v.suggested_end, v.suggested_label = overlap[0]
                        v.suggested_text = inp.text[overlap[0][0]:overlap[0][1]]
                verdicts.append(v)
            missing = [MissingEntity(s, e, lab, inp.text[s:e]) for (s, e, lab) in sorted(gold)
                       if not any(ps < e and s < pe for ps, pe, _ in pred_spans)
                       and self.rng.random() < self.missing_recall]
            out.append(JudgeResult(text=inp.text, verdicts=verdicts, missing=missing,
                                   parent_asin=inp.parent_asin, model="simulated-judge"))
        return out


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class SystemConfig:
    arm: str = "A3"
    seed: int = 0
    n_seed: int = 100
    budget: int = 50
    n_rounds: int = 8
    replay_ratio: float = 0.8            # old share of the mix (Level 2: 20/80 new/old beats 75/25)
    retrain_epochs: int = 8
    retrain_learn_rate: float = 0.0005
    start_epochs: int = 15
    ingest_batch: int = 600
    target_precision: float = 0.9
    gate_z: float = DEFAULT_GATE_Z       # tau criterion: Wilson LB (z SEs) of dev precision >= target
    calibrator: str = DEFAULT_CALIBRATOR  # isotonic | per-label | features (gate confidence)
    max_judge_per_round: Optional[int] = None  # cap on Judge calls per round (None = no cap)
    requeue_deferred: bool = False       # deferred records go back to the tail of the ingest queue
    use_judge: bool = True
    use_synthetic: bool = True
    synthetic_per_round: int = 20
    max_synthetic_share: float = 0.2
    stratified: bool = True
    prioritise: bool = True
    confidence_bypass: bool = True
    review_ranker: str = "neyman"        # neyman | ltr
    swap_gate: bool = True
    beam_width: int = 4
    judge_kind: str = "simulated"        # simulated | llm
    judge_params: Dict[str, Any] = field(default_factory=dict)


def arm_config(arm: str, **overrides) -> SystemConfig:
    """Named A3-family arms and ablations."""
    presets = {
        "A3": {},
        "A3-LTR": {"review_ranker": "ltr"},
        "A3-no-judge": {"use_judge": False},
        "A3-no-synthetic": {"use_synthetic": False},
        "A3-no-stratification": {"stratified": False},
        "A3-no-prioritisation": {"prioritise": False},
        "A3-no-bypass": {"confidence_bypass": False},
    }
    if arm not in presets:
        raise ValueError(f"Unknown system arm {arm!r}; expected one of {sorted(presets)}")
    return SystemConfig(arm=arm, **{**presets[arm], **overrides})


# ---------------------------------------------------------------------------
# A3 family
# ---------------------------------------------------------------------------


def _test_strat(data) -> Optional[List[Dict[str, Any]]]:
    """The stratified test set, or None (GoldData without one / before it exists)."""
    strat = getattr(data, "test_strat", None)
    return list(strat) if strat else None


def _final_strat(strat: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Final-summary keys for the stratified test set (None when absent)."""
    if not strat:
        return {"final_strat_f": None, "final_strat_macro_f": None, "final_strat_category_f_std": None}
    return {"final_strat_f": strat["ents_f"], "final_strat_macro_f": strat["macro_f"],
            "final_strat_category_f_std": strat["category_f_std"]}


def _span_precision(items, gold_by_asin, nlp) -> Dict[str, float]:
    tp = n = 0
    for asin, text, spans in items:
        if not spans:
            continue
        gold = gold_spans_for(nlp, text, gold_by_asin[asin]["entities"])
        for s in spans:
            n += 1
            tp += tuple(s) in gold
    return {"n": n, "precision": round(tp / n, 4) if n else None}


def run_closed_loop(
    cfg: SystemConfig,
    data: GoldData,
    cache_dir: Path,
    judge_factory=None,
    generator=None,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run one A3-family arm for one seed. See module docstring.

    ``judge_factory(model) -> judge`` builds the Judge each round (default:
    ``SimulatedJudge`` with ``cfg.judge_params``). ``generator`` is a
    ``SyntheticGenerator`` (needs an LLM); without one, synthetic data is off.
    """
    from ecommerce_ner.al_strategies import OnlineLTRSampler, count_corrections
    from ecommerce_ner.curation import curate_training_set
    from ecommerce_ner.judge import judge_error_detection_metrics
    from ecommerce_ner.kg import KnowledgeGraph
    from ecommerce_ner.synthetic import rare_labels
    from ecommerce_ner.trainer import EcommerceNERTrainer
    from ecommerce_ner.triage import TriagePipeline, select_review_batch

    t_run = time.time()
    rng = np.random.default_rng(cfg.seed + 104729)
    seeds = seed_set(data.pool, cfg.n_seed, cfg.seed)
    seed_ids = {g["parent_asin"] for g in seeds}
    gold_by_asin = {g["parent_asin"]: g for g in data.pool}
    labelled = [dict(g, action="approved") for g in seeds]
    unprocessed = [g for g in data.pool if g["parent_asin"] not in seed_ids]
    if cfg.prioritise:
        unprocessed.sort(key=lambda g: -demand_score(data.record(g).rating_number, g.get("category")))
    else:
        unprocessed = [unprocessed[int(i)] for i in rng.permutation(len(unprocessed))]
    demand = data.demand()
    use_synthetic = cfg.use_synthetic and generator is not None
    kg = KnowledgeGraph()

    model = train_start_model(seeds, data.dev, start_model_dir(cache_dir, cfg.seed, cfg.n_seed), cfg.seed,
                              cfg.start_epochs)
    oracle = GoldOracle(data.pool, nlp=model.nlp)
    workdir = Path(tempfile.mkdtemp(prefix=f"sys_{cfg.arm}_s{cfg.seed}_"))
    trainer = EcommerceNERTrainer(_config(workdir, cfg.seed))
    ltr = OnlineLTRSampler(model, random_state=cfg.seed) if cfg.review_ranker == "ltr" else None

    test_strat = _test_strat(data)

    def evaluate(m):
        strat = evaluate_detailed(m, test_strat, demand=demand) if test_strat is not None else None
        return evaluate_detailed(m, data.test, demand=demand), strat, trainer.evaluate(m, list(data.dev))["ents_f"]

    test_m, strat_m, dev_f = evaluate(model)
    curve = [{"round": 0, "labels": len(labelled), "human_labels": 0, "test": test_m, "test_strat": strat_m,
              "dev_f": dev_f}]
    deferred_total = 0                    # deferral events (a requeued record can count again)
    deferred_unique: set = set()          # distinct deferred ASINs
    llm_tokens = 0
    try:
        for rnd in range(1, cfg.n_rounds + 1):
            if not unprocessed:
                break
            batch, unprocessed = unprocessed[: cfg.ingest_batch], unprocessed[cfg.ingest_batch:]
            records = []
            for g in batch:
                rec = data.record(g)
                records.append({"parent_asin": g["parent_asin"], "text": g["text"], "brand_hint": g.get("brand_hint", ""),
                                "category": g.get("category", ""), "features_text": rec.features_text,
                                "description_text": rec.description_text})

            # Stage 2: calibrate the gate on gold dev for the current model.
            cal = calibrate_model(model, list(data.dev), target_precision=cfg.target_precision,
                                  beam_width=cfg.beam_width, random_state=cfg.seed + rnd,
                                  calibrator=cfg.calibrator, z=cfg.gate_z)
            tau = cal.report["threshold"]["tau"]
            judge = None
            if cfg.use_judge:
                judge = judge_factory(model) if judge_factory else SimulatedJudge(
                    data.pool, model.nlp, random_state=cfg.seed * 1000 + rnd, **cfg.judge_params)
            usage0 = judge.client.usage.snapshot() if judge is not None and getattr(judge, "client", None) else None
            triage = TriagePipeline(model, tau=tau, calibrator=cal, judge=judge, kg=kg,
                                    bypass=cfg.confidence_bypass, beam_width=cfg.beam_width,
                                    random_state=cfg.seed * 1000 + rnd, max_judge=cfg.max_judge_per_round)
            outcome = triage.run(records)
            if usage0 is not None:
                llm_tokens += judge.client.usage.since(usage0).total_tokens

            # Stage 4: human review of the disagreement pool.
            pool = outcome.disagreement_pool
            if ltr is not None:
                from ecommerce_ner.uncertainty import score_texts
                ltr.set_model(model)
                pool_recs = [data.record(gold_by_asin[it.record["parent_asin"]]) for it in pool]
                feats = score_texts(model, [r.title for r in pool_recs], beam_width=cfg.beam_width)
                cands = ltr.sample(pool_recs, cfg.budget, scores={r.parent_asin: f for r, f in zip(pool_recs, feats)})
                by_asin = {it.record["parent_asin"]: it for it in pool}
                review = [by_asin[c.parent_asin] for c in cands]
            else:
                review = select_review_batch(pool, cfg.budget, stratified=cfg.stratified,
                                             random_state=cfg.seed * 1000 + rnd)
            if len(review) < cfg.budget:  # fill from the batch's most uncertain unreviewed items
                chosen = {it.record["parent_asin"] for it in review}
                rest = sorted((it for it in outcome.items if it.record["parent_asin"] not in chosen),
                              key=lambda it: -(it.uncertain_spans + len(it.missing_mandatory)))
                review += rest[: cfg.budget - len(review)]

            class _C:  # oracle input: asin + the pre-annotation shown to the human
                def __init__(self, it):
                    self.parent_asin, self.model_predictions = it.record["parent_asin"], it.predictions
            human = oracle.label([_C(it) for it in review])

            # Deferred (over the Judge budget) and not reviewed: optionally to the tail of the queue.
            reviewed = {it.record["parent_asin"] for it in review}
            deferred = [it.record["parent_asin"] for it in outcome.items
                        if it.route == "deferred" and it.record["parent_asin"] not in reviewed]
            deferred_total += len(deferred)
            deferred_unique.update(deferred)
            if cfg.requeue_deferred and deferred:
                unprocessed = unprocessed + [gold_by_asin[a] for a in deferred]
            if ltr is not None:
                ltr.feedback({a["parent_asin"]: a["corrections"] for a in human})

            # Stage 5: curate (+ synthetic) and retrain; swap only if dev F1 holds.
            synthetic, syn_stats = [], {}
            if use_synthetic:
                targets = rare_labels(labelled + human, k=2)
                syn_batch = generator.generate(targets, cfg.synthetic_per_round, examples=human[:8] or labelled[:8])
                synthetic, syn_stats = syn_batch.items, syn_batch.stats
                llm_tokens += int((syn_batch.usage or {}).get("prompt_tokens", 0)
                                  + (syn_batch.usage or {}).get("completion_tokens", 0))
            eval_texts = [g["text"] for g in list(data.dev) + list(data.test) + list(test_strat or [])]
            curated = curate_training_set(human, synthetic, max_synthetic_share=cfg.max_synthetic_share,
                                          eval_texts=eval_texts)
            history = list(labelled)
            labelled.extend(human)
            if curated.items:
                cand, _ = trainer.retrain(curated.items, base_model_path=_save_current(model, workdir, rnd),
                                          historical_data=history, val_data=list(data.dev),
                                          replay_ratio=cfg.replay_ratio, n_epochs=cfg.retrain_epochs,
                                          learn_rate=cfg.retrain_learn_rate, seed=cfg.seed * 1000 + rnd)
                cand_test, cand_strat, cand_dev = evaluate(cand)
                swapped = not cfg.swap_gate or cand_dev >= curve[-1]["dev_f"]
            else:  # curation kept nothing (e.g. every label overlaps an eval set): no retrain this round
                logger.warning(f"[{cfg.arm} s{cfg.seed}] round {rnd}: nothing to train on after curation")
                cand_test, cand_strat, cand_dev, swapped = test_m, strat_m, dev_f, False
            if swapped:
                model, test_m, strat_m, dev_f = cand, cand_test, cand_strat, cand_dev
            _cleanup_models(workdir, keep=rnd)

            # KG / Judge quality on this batch (exact audit: the pool is gold-labelled).
            auto_spans, judge_spans = [], []
            for it in outcome.items:  # exactly what triage ingested, by route
                key = (it.record["parent_asin"], it.record["text"])
                for route, acc in (("auto", auto_spans), ("judge", judge_spans)):
                    spans = it.ingested.get(route) or []
                    if spans:
                        acc.append((*key, [(e["start_char"], e["end_char"], e["label"]) for e in spans]))
            judged = [it for it in outcome.items if it.judge is not None]
            judge_metrics = judge_error_detection_metrics(
                [it.predictions for it in judged], [it.judge for it in judged],
                [list(gold_spans_for(model.nlp, it.record["text"], gold_by_asin[it.record["parent_asin"]]["entities"]))
                 for it in judged]) if judged else {}

            curve.append({
                "round": rnd, "labels": len(labelled), "human_labels": oracle.labels_spent,
                "test": test_m, "test_strat": strat_m, "dev_f": dev_f, "swapped": swapped,
                "candidate_test_f": cand_test["ents_f"],
                "tau": tau, "calibration": {"calibrator": cal.name,
                                            **{k: cal.report.get(k) for k in ("ece_raw", "ece_calibrated",
                                                                               "brier_calibrated", "record_auto_rate")},
                                            "span_pass_rate": cal.report["threshold"]["pass_rate"]},
                "triage": outcome.stats, "review_pool": len(pool), "deferred": len(deferred),
                "requeued": len(deferred) if cfg.requeue_deferred else 0,
                "kg_auto": _span_precision(auto_spans, gold_by_asin, model.nlp),
                "kg_judge_verified": _span_precision(judge_spans, gold_by_asin, model.nlp),
                "judge": {k: judge_metrics[k] for k in ("detection", "approved_error_rate", "flag_rate")
                          if k in judge_metrics},
                "synthetic": {"generated": len(synthetic), "kept": curated.stats.get("kept", {}), **syn_stats},
                "llm_tokens_total": llm_tokens,
            })
            logger.info(f"[{cfg.arm} s{cfg.seed}] round {rnd}: human={oracle.labels_spent} "
                        f"test F1={test_m['ents_f']:.4f} pool={len(pool)} tau={tau:.3f} ({cal.name}) "
                        f"judged={outcome.stats['n_judged']} deferred={len(deferred)} "
                        f"KG auto P={curve[-1]['kg_auto']['precision']}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    xs = [c["labels"] for c in curve]
    result = {
        "arm": cfg.arm, "config": {**dataclasses.asdict(cfg), "strategy": cfg.arm,
                                   "synthetic_active": use_synthetic}, "curve": curve,
        "judge_kind": cfg.judge_kind if cfg.use_judge else "none",
        "final_test_f": curve[-1]["test"]["ents_f"], "final_macro_f": curve[-1]["test"]["macro_f"],
        "final_category_f_std": curve[-1]["test"]["category_f_std"],
        **_final_strat(curve[-1].get("test_strat")),
        "auc_f": round(_learning_curve_auc(xs, [c["test"]["ents_f"] for c in curve]), 4),
        "auc_macro_f": round(_learning_curve_auc(xs, [c["test"]["macro_f"] for c in curve]), 4),
        "labels_spent": oracle.labels_spent, "llm_tokens": llm_tokens, "kg": kg.stats(),
        "judge_calls": sum(c.get("triage", {}).get("n_judged", 0) for c in curve), "deferred_total": deferred_total,
        "deferred_unique": len(deferred_unique),
        "wall_time_s": round(time.time() - t_run, 1),
    }
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def run_upper_bound(data: GoldData, seed: int, out_path: Optional[Path] = None, epochs: int = 15) -> Dict[str, Any]:
    """Every pool item labelled: train from the base model on all of gold_train."""
    from ecommerce_ner.trainer import EcommerceNERTrainer
    t0 = time.time()
    workdir = Path(tempfile.mkdtemp(prefix=f"upper_s{seed}_"))
    try:
        cfg = _config(workdir, seed)
        model, _ = EcommerceNERTrainer(cfg).train(list(data.pool), val_data=list(data.dev), n_epochs=epochs,
                                                  output_dir=workdir / "model", seed=seed)
        test = evaluate_detailed(model, data.test, demand=data.demand())
        test_strat = _test_strat(data)
        strat = evaluate_detailed(model, test_strat, demand=data.demand()) if test_strat is not None else None
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    result = {"arm": "upper-bound", "config": {"seed": seed, "strategy": "upper-bound", "replay_ratio": None,
                                               "budget": len(data.pool)},
              "curve": [{"round": 0, "labels": len(data.pool), "test": test, "test_strat": strat}],
              "final_test_f": test["ents_f"], "final_macro_f": test["macro_f"],
              "final_category_f_std": test["category_f_std"], **_final_strat(strat),
              "auc_f": test["ents_f"], "auc_macro_f": test["macro_f"],
              "labels_spent": len(data.pool), "wall_time_s": round(time.time() - t0, 1)}
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
