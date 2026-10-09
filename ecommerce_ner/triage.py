"""Judge-gated triage: stages 2-4 of the closed-loop architecture.

For a batch of catalog records:

    NER + calibrated confidence   (``uncertainty.predict_with_confidence``)
    confidence gate               span confident  <=> calibrated score >= tau
      all spans confident and no mandatory label missing
                                  -> route "auto": straight into the KG
      otherwise                   -> the LLM Judge sees the whole title's
                                     predictions + catalog context
    Judge agrees                  -> confident spans "auto", the rest ingested
                                     as route "judge" with judge_verified=True;
                                     ``audit_rate`` of them sampled for audit
                                     (the Judge can share NER blind spots)
    Judge disagrees / fails       -> the disagreement pool (human review);
                                     confident spans are still auto-ingested
    Judge budget (``max_judge``)  -> at most N records per run go to the Judge,
                                     least confident first (min calibrated span
                                     confidence; no spans = 0); the rest are
                                     route "deferred": neither judged nor
                                     ingested (the caller may re-queue them)

``select_review_batch`` then picks the human budget from the disagreement
pool with Neyman allocation across categories (S_h from each item's
disagreement score) and the most-disputed items first within a stratum.
Pool items are Studio queue rows (``model_predictions`` = NER spans) with
the Judge's verdicts and suggested fix attached, so the Studio can show the
verdict beside the NER spans.
"""

import logging
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ecommerce_ner.strata import build_strata, neyman_allocation

logger = logging.getLogger(__name__)


@dataclass
class TriageItem:
    record: Dict[str, Any]
    predictions: List[Dict[str, Any]]
    route: str                              # auto | judge_agreed | disputed | deferred
    judge: Optional[Any] = None             # JudgeResult
    uncertain_spans: int = 0
    missing_mandatory: List[str] = field(default_factory=list)
    ingested: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)  # KG route -> spans ingested

    @property
    def disagreement(self) -> float:
        """How contested the item is, in [0, 1]: share of NER spans the Judge
        flagged plus a term for suggested missing entities; 1 on Judge failure."""
        if self.judge is None:
            return 0.0
        if not self.judge.ok:
            return 1.0
        n = max(len(self.judge.verdicts), 1)
        return float(min(1.0, len(self.judge.flagged) / n + 0.25 * len(self.judge.missing)))

    def queue_row(self) -> Dict[str, Any]:
        r = self.record
        row = {
            "parent_asin": r.get("parent_asin"), "text": r.get("text") or r.get("title"),
            "brand_hint": r.get("brand_hint", r.get("brand", "")), "category": r.get("category", r.get("main_category", "")),
            "uncertainty_score": round(self.disagreement, 4), "diversity_score": 0.5,
            "combined_priority": round(self.disagreement, 4), "model_predictions": self.predictions,
            "route": self.route,
        }
        if self.judge is not None:
            row["judge"] = {
                "agrees": self.judge.agrees, "error": self.judge.error, "model": self.judge.model,
                "verdicts": [{"start": v.start, "end": v.end, "label": v.label, "text": v.text, "verdict": v.verdict,
                              "suggested_label": v.suggested_label, "suggested_text": v.suggested_text,
                              "rationale": v.rationale} for v in self.judge.verdicts],
                "missing": [{"start": m.start, "end": m.end, "label": m.label, "text": m.text}
                            for m in self.judge.missing],
                "suggested_entities": self.judge.corrected_entities(),
            }
        return row


@dataclass
class TriageOutcome:
    items: List[TriageItem]
    audit_sample: List[Dict[str, Any]]
    stats: Dict[str, Any]

    @property
    def disagreement_pool(self) -> List[TriageItem]:
        return [i for i in self.items if i.route == "disputed"]


class TriagePipeline:
    """Confidence gate -> Judge -> disagreement pool, ingesting into a KG.

    Args:
        model: the NER model.
        tau: calibrated-confidence threshold of the gate (tune it on gold dev
            with ``ConfidenceCalibrator.tune_threshold`` for a target KG precision).
        calibrator: maps raw beam confidences to probabilities; without one the
            raw score is gated.
        judge: an ``LLMJudge`` (or anything with ``judge_batch``); ``None``
            sends every uncertain record straight to the disagreement pool (the
            no-Judge ablation).
        kg: a ``KnowledgeGraph`` to ingest into (optional).
        bypass: ``False`` sends every record to the Judge (the
            no-confidence-bypass ablation).
        judge_missing_mandatory: records missing BRAND / PRODUCT_TYPE go to the
            Judge even when every predicted span is confident.
        max_judge: cap on Judge calls per ``run`` (``None`` = no cap). Records
            that need the Judge beyond the cap are ranked deterministically --
            lowest min span confidence first, then more uncertain spans, then
            input order -- and the overflow is deferred (not judged, not
            ingested, counted in ``stats``). Only applies when a Judge is set.
    """

    def __init__(self, model, tau: float = 0.9, calibrator=None, judge=None, kg=None, bypass: bool = True,
                 judge_missing_mandatory: bool = True, audit_rate: float = 0.05, beam_width: int = 4,
                 judge_workers: int = 8, model_version: Optional[str] = None, random_state: int = 42,
                 max_judge: Optional[int] = None):
        self.model, self.tau, self.calibrator = model, tau, calibrator
        self.judge, self.kg, self.bypass = judge, kg, bypass
        self.judge_missing_mandatory = judge_missing_mandatory
        self.audit_rate, self.beam_width, self.judge_workers = audit_rate, beam_width, judge_workers
        self.model_version = model_version
        self.max_judge = max_judge
        self.rng = random.Random(random_state)

    def confidence(self, ent: Dict[str, Any]) -> float:
        return float(ent.get("calibrated_score", ent["score"]))

    def judge_priority(self, item: TriageItem, index: int) -> tuple:
        """Sort key for the Judge budget: least confident record first."""
        min_conf = min((self.confidence(e) for e in item.predictions), default=0.0)
        return (min_conf, -item.uncertain_spans, -len(item.missing_mandatory), index)

    def kg_spans(self, item: TriageItem) -> Dict[str, List[Dict[str, Any]]]:
        """Spans of ``item`` that go into the KG, by route (``auto`` | ``judge``).

        * auto-routed record: every span, route ``auto``;
        * deferred / disputed-without-Judge: confident spans only (bypass on);
        * judged record, bypass on: confident spans the Judge did not flag go in
          as ``auto``; if the Judge fully agreed, the uncertain spans go in as
          ``judge`` (judge-verified);
        * judged record, bypass off (the no-bypass ablation): nothing skips the
          Judge -- all spans of a judge-agreed record go in as ``judge``, and a
          disputed record ingests nothing.
        """
        if item.route == "deferred":
            return {}
        if item.route == "auto":
            return {"auto": list(item.predictions)}
        confident = [e for e in item.predictions if self.confidence(e) >= self.tau]
        uncertain = [e for e in item.predictions if self.confidence(e) < self.tau]
        res = item.judge
        if res is None:
            return {"auto": confident} if self.bypass else {}
        if not self.bypass:
            return {"judge": list(item.predictions)} if item.route == "judge_agreed" else {}

        def flagged(e):
            v = res.verdict_for(e["start_char"], e["end_char"], e["label"])
            return v is not None and v.flagged

        out = {"auto": [e for e in confident if not flagged(e)]}
        if item.route == "judge_agreed":
            out["judge"] = uncertain
        return out

    def run(self, records: Sequence[Dict[str, Any]], context_fields: Sequence[str] = ()) -> TriageOutcome:
        """Triage ``records`` (dicts with parent_asin, text, brand_hint, category, ...)."""
        from ecommerce_ner.uncertainty import MANDATORY_LABELS, predict_with_confidence

        texts = [r.get("text") or r.get("title") or "" for r in records]
        preds = predict_with_confidence(self.model, texts, beam_width=self.beam_width, calibrator=self.calibrator)
        items: List[TriageItem] = []
        to_judge: List[int] = []
        for i, (rec, (_, ents, _, _)) in enumerate(zip(records, preds)):
            uncertain = sum(self.confidence(e) < self.tau for e in ents)
            found = {e["label"] for e in ents}
            missing = [lab for lab in MANDATORY_LABELS if lab not in found]
            needs_judge = (not self.bypass) or uncertain > 0 or not ents or (self.judge_missing_mandatory and missing)
            items.append(TriageItem(dict(rec), ents, "auto", uncertain_spans=uncertain, missing_mandatory=missing))
            if needs_judge:
                to_judge.append(i)

        deferred: List[int] = []
        if self.judge is not None and self.max_judge is not None and len(to_judge) > self.max_judge:
            ranked = sorted(to_judge, key=lambda i: self.judge_priority(items[i], i))
            keep = set(ranked[: max(self.max_judge, 0)])
            deferred = [i for i in to_judge if i not in keep]
            to_judge = [i for i in to_judge if i in keep]
            for i in deferred:
                items[i].route = "deferred"

        if to_judge and self.judge is not None:
            from ecommerce_ner.judge import JudgeInput
            inputs = [JudgeInput.from_record(items[i].record, items[i].predictions, context_fields=context_fields)
                      for i in to_judge]
            results = self.judge.judge_batch(inputs, max_workers=self.judge_workers)
            for i, res in zip(to_judge, results):
                items[i].judge = res
                items[i].route = "judge_agreed" if res.agrees else "disputed"
        else:
            for i in to_judge:
                items[i].route = "disputed"

        audit: List[Dict[str, Any]] = []
        n_triples = {"auto": 0, "judge": 0}
        for it in items:
            it.ingested = self.kg_spans(it)
            if self.kg is not None:
                for route, spans in it.ingested.items():
                    if spans:
                        n_triples[route] += len(self.kg.add_record(
                            it.record, [dict(e, score=self.confidence(e)) for e in spans], route=route,
                            judge_verified=route == "judge", model_version=self.model_version))
            if it.route == "judge_agreed":
                verified = it.ingested.get("judge", [])
                for e in verified:
                    if self.rng.random() < self.audit_rate:
                        audit.append({"parent_asin": it.record.get("parent_asin"), "text": it.record.get("text"),
                                      "span": [e["start_char"], e["end_char"], e["label"]], "surface": e["text"],
                                      "audit": {"correct": None, "notes": ""}})

        routes = [it.route for it in items]
        stats = {
            "n_records": len(items),
            "routes": {r: routes.count(r) for r in ("auto", "judge_agreed", "disputed", "deferred")},
            "n_deferred": len(deferred),
            "max_judge": self.max_judge,
            "n_judged": sum(it.judge is not None for it in items),
            "n_judge_errors": sum(it.judge is not None and not it.judge.ok for it in items),
            "n_spans": sum(len(it.predictions) for it in items),
            "n_uncertain_spans": sum(it.uncertain_spans for it in items),
            "triples_added": n_triples,
            "audit_sample": len(audit),
            "tau": self.tau,
            "calibrator": getattr(self.calibrator, "name", None),
        }
        usage = getattr(getattr(self.judge, "client", None), "usage", None)
        if usage is not None and hasattr(usage, "to_dict"):
            stats["llm_usage"] = usage.to_dict()
        logger.info(f"triage: {stats['routes']} ({stats['n_judged']} judged)")
        return TriageOutcome(items, audit, stats)


def select_review_batch(
    pool: Sequence[TriageItem],
    budget: int,
    stratified: bool = True,
    min_stratum_size: int = 5,
    random_state: int = 42,
) -> List[TriageItem]:
    """Human budget from the disagreement pool (stage 4).

    ``stratified``: Neyman allocation across categories with S_h =
    sqrt(p (1 - p)), p = mean disagreement in the stratum; most-disputed
    first within each stratum. Otherwise simply the top-``budget`` by
    disagreement (the no-stratification ablation).
    """
    pool = list(pool)
    if budget <= 0 or not pool:
        return []
    rng = np.random.default_rng(random_state)
    tiebreak = {id(it): rng.random() for it in pool}
    key = lambda it: (-it.disagreement, tiebreak[id(it)])
    if not stratified:
        return sorted(pool, key=key)[:budget]
    strata = build_strata([it.record.get("category", it.record.get("main_category")) for it in pool], min_stratum_size)
    groups: Dict[str, List[TriageItem]] = {}
    for it, h in zip(pool, strata):
        groups.setdefault(h, []).append(it)
    spreads = {}
    for h, its in groups.items():
        p = float(np.mean([min(max(it.disagreement, 0.05), 0.95) for it in its]))
        spreads[h] = float(np.sqrt(p * (1 - p)))
    alloc = neyman_allocation({h: len(v) for h, v in groups.items()}, spreads, budget)
    out: List[TriageItem] = []
    for h, n_h in alloc.items():
        out.extend(sorted(groups[h], key=key)[:n_h])
    return sorted(out, key=key)
