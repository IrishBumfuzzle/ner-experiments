"""Batched uncertainty ("doubt") scoring for the unlabelled pool (AL guide step 1).

``score_texts`` runs the NER pipe over many texts with ``nlp.pipe`` (the NER
component carries its own tok2vec, so the other pipes are skipped) and, when
``beam_width > 1``, one batched ``beam_parse`` to get per-entity confidences
and the parse-level margin / entropy. Per text it returns ``DoubtFeatures``:

    coverage       tagged tokens / non-punctuation tokens
    mean/min_conf  confidence of each emitted (greedy) entity, consistent with
                   how it was produced: the product of the per-step softmax
                   probabilities (over the valid actions) of the greedy actions
                   that built the span (``greedy_score``; ``confidence="greedy"``,
                   the default). The model is trained and decoded greedily, and
                   its width-k beam often does not contain the parse
                   ``nlp.pipe`` emits, so the beam marginal (``score``) of an
                   emitted entity is 0 whenever the search diverged -- even
                   though such entities are about as often right as any other.
                   ``confidence="beam"`` keeps the old beam-marginal definition
                   (for reproducing earlier runs). With a fitted
                   ``ConfidenceCalibrator`` the calibrated beam score is used
                   (calibrators are fitted on ``score``).
    margin         top-1 minus top-2 parse probability of the width-k BEAM
                   distribution (not of the emitted parse, which may be absent
                   from the beam; see ``greedy_in_beam``)
    entropy        entropy of that beam parse distribution (nats)
    missing        mandatory labels (default BRAND, PRODUCT_TYPE) the model did
                   not find -- the guide's "missing mandatory BRAND or category"
    doubt          0.6 * (1 - coverage) + 0.4 * (1 - mean_conf)
                   + mandatory_weight * (fraction of mandatory labels missing),
                   clipped to [0, 1]; 0.95 when no entity is predicted. The
                   first two terms are the hybrid sampler's heuristic
                   (``EmbeddingStore.calculate_uncertainty``), kept comparable.

``score_pool_csv`` is the batch job that scores the whole 88k corpus once and
caches the result (``.npz``) so samplers can pre-select without rescoring.
"""

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ecommerce_ner.config import EntityTaxonomy
from ecommerce_ner.model import EcommerceNERModel

logger = logging.getLogger(__name__)

MANDATORY_LABELS: Tuple[str, ...] = ("BRAND", "PRODUCT_TYPE")
LABELS: Tuple[str, ...] = tuple(EntityTaxonomy().all_labels)


@dataclass
class DoubtFeatures:
    """Uncertainty features of one text under the current model."""
    n_tokens: int
    n_entities: int
    coverage: float
    mean_conf: float
    min_conf: float
    margin: float
    entropy: float
    missing: Tuple[str, ...]
    doubt: float
    entities: List[Dict[str, Any]] = field(default_factory=list)
    greedy_in_beam: bool = True     # the width-k beam contained the emitted (greedy) parse
    n_not_in_beam: int = 0          # emitted entities no beam parse contains (beam score 0)

    @property
    def missing_mandatory(self) -> bool:
        return bool(self.missing)

    def label_counts(self) -> np.ndarray:
        counts = np.zeros(len(LABELS))
        for e in self.entities:
            if e["label"] in LABELS:
                counts[LABELS.index(e["label"])] += 1
        return counts

    def vector(self) -> np.ndarray:
        """Fixed-length numeric features (used as online-LTR context)."""
        return np.concatenate([
            [1.0, self.doubt, 1.0 - self.coverage, 1.0 - self.mean_conf, 1.0 - self.min_conf,
             1.0 - self.margin, min(self.entropy, 3.0) / 3.0, min(self.n_entities, 20) / 20.0,
             min(self.n_tokens, 60) / 60.0],
            [float(lab in self.missing) for lab in MANDATORY_LABELS],
            np.minimum(self.label_counts(), 5.0) / 5.0,
        ])


FEATURE_NAMES: Tuple[str, ...] = (
    "bias", "doubt", "coverage_gap", "low_mean_conf", "low_min_conf", "low_margin",
    "beam_entropy", "n_entities", "n_tokens",
    *(f"missing_{lab}" for lab in MANDATORY_LABELS),
    *(f"count_{lab}" for lab in LABELS),
)


def doubt_score(
    coverage: float,
    mean_conf: float,
    n_entities: int,
    n_missing: int,
    n_mandatory: int,
    mandatory_weight: float = 0.2,
) -> float:
    """The doubt heuristic (see module docstring)."""
    if n_entities == 0:
        return 0.95
    base = 0.6 * max(0.0, 1.0 - coverage) + 0.4 * max(0.0, 1.0 - mean_conf)
    if n_mandatory:
        base += mandatory_weight * n_missing / n_mandatory
    return float(min(1.0, max(0.0, base)))


def beam_statistics(nlp, docs, beam_width: int) -> List[Tuple[Dict[Tuple[int, int, str], float], float, float, List[set]]]:
    """Per doc: (span marginals keyed by (start_tok, end_tok, label), margin, entropy,
    entity sets of the beam's final parses)."""
    ner = nlp.get_pipe("ner")
    beams = ner.beam_parse(list(docs), beam_width=beam_width)
    out = []
    for beam in beams:
        marg: Dict[Tuple[int, int, str], float] = {}
        probs = []
        parses = []
        for prob, ents in ner.moves.get_beam_parses(beam):
            probs.append(float(prob))
            parses.append({tuple(e) for e in ents})
            for start, end, label in ents:
                key = (start, end, label)
                marg[key] = marg.get(key, 0.0) + float(prob)
        probs.sort(reverse=True)
        margin = probs[0] - probs[1] if len(probs) >= 2 else (probs[0] if probs else 0.0)
        p = np.asarray(probs)
        p = p[p > 0]
        entropy = float(-(p * np.log(p)).sum()) if p.size else 0.0
        out.append((marg, float(min(1.0, max(0.0, margin))), entropy, parses))
    return out


def greedy_action_probs(nlp, docs) -> List[List[float]]:
    """Per doc, the softmax probability (over the valid actions) of each greedy
    action -- one action per token for the BILUO NER system, so entry i belongs
    to token i. Replays greedy decoding step by step with the same action
    scores ``nlp.pipe`` uses (argmax over valid actions)."""
    ner = nlp.get_pipe("ner")
    docs = list(docs)
    out: List[List[float]] = [[] for _ in docs]
    if not docs:
        return out
    names = [ner.moves.get_class_name(i) for i in range(ner.moves.n_moves)]
    states = ner.moves.init_batch(docs)
    step = ner.model.predict(docs)
    try:
        active = [(i, st) for i, st in enumerate(states) if not st.is_final()]
        while active:
            scores = np.asarray(step.predict([st for _, st in active]), dtype=float)
            for row, (i, st) in zip(scores, active):
                valid = np.fromiter((ner.moves.is_valid(st, nm) for nm in names), bool, len(names))
                if not valid.any():
                    raise RuntimeError("no valid NER action")
                z = np.where(valid, row, -np.inf)
                best = int(np.argmax(z))
                e = np.exp(z - z[best])
                out[i].append(float(e[best] / e.sum()))
                ner.moves.apply_transition(st, names[best])
            active = [(i, st) for i, st in active if not st.is_final()]
    finally:
        step.clear_memory()
    return out


def predict_with_confidence(
    model: EcommerceNERModel,
    texts: Sequence[str],
    beam_width: int = 4,
    batch_size: int = 256,
    calibrator=None,
    greedy_scores: bool = False,
) -> List[Tuple[Any, List[Dict[str, Any]], float, float]]:
    """Greedy NER entities with confidences for many texts.

    Returns per text ``(doc, entities, margin, entropy)``; each entity dict has
    ``text, label, start_char, end_char, start_token, end_token`` and

        score         beam marginal over a width-``beam_width`` beam (0 when no
                      beam parse contains the span; 1.0 when beam_width <= 1)
        in_beam       False when no beam parse contains the span, i.e. its
                      ``score`` of 0 reflects beam-search divergence, not a
                      low-probability span
        greedy_score  product of the greedy actions' softmax probabilities over
                      the span (only with ``greedy_scores=True``; ``score_texts``
                      uses it for the doubt)

    ``doc.user_data["greedy_in_beam"]`` records whether the beam contained the
    whole emitted parse. If a calibrator is given, each entity also gets
    ``calibrated_score`` (via its ``calibrate_entities(doc, ents, margin,
    entropy)`` when it has one, so a span-feature calibrator sees the doc; else
    ``transform(scores, labels)``).
    """
    nlp = model.nlp
    results = []
    texts = list(texts)
    for lo in range(0, len(texts), batch_size):
        chunk = texts[lo: lo + batch_size]
        with nlp.select_pipes(enable=["ner"]):
            docs = list(nlp.pipe(chunk, batch_size=batch_size))
        if beam_width > 1:
            stats = beam_statistics(nlp, [nlp.make_doc(t) for t in chunk], beam_width)
        else:
            stats = [({}, 1.0, 0.0, None)] * len(docs)
        steps = greedy_action_probs(nlp, [nlp.make_doc(t) for t in chunk]) if greedy_scores else None
        for j, (doc, (marg, margin, entropy, parses)) in enumerate(zip(docs, stats)):
            ents = []
            for ent in doc.ents:
                key = (ent.start, ent.end, ent.label_)
                score = marg.get(key, 0.0) if beam_width > 1 else 1.0
                e = {
                    "text": ent.text, "label": ent.label_,
                    "start_char": ent.start_char, "end_char": ent.end_char,
                    "start_token": ent.start, "end_token": ent.end,
                    "score": round(float(min(1.0, max(0.0, score))), 4),
                    "in_beam": beam_width <= 1 or key in marg,
                }
                if steps is not None:
                    e["greedy_score"] = round(float(np.prod(steps[j][ent.start:ent.end])), 4)
                ents.append(e)
            emitted = {(e.start, e.end, e.label_) for e in doc.ents}
            doc.user_data["greedy_in_beam"] = parses is None or any(p == emitted for p in parses)
            if calibrator is not None and ents:
                if hasattr(calibrator, "calibrate_entities"):  # span-feature calibrators need the doc
                    cal = calibrator.calibrate_entities(doc, ents, margin, entropy)
                else:
                    cal = calibrator.transform([e["score"] for e in ents], labels=[e["label"] for e in ents])
                for e, c in zip(ents, cal):
                    e["calibrated_score"] = round(float(c), 4)
            results.append((doc, ents, margin, entropy))
    return results


def score_texts(
    model: EcommerceNERModel,
    texts: Sequence[str],
    beam_width: int = 4,
    batch_size: int = 256,
    mandatory: Sequence[str] = MANDATORY_LABELS,
    mandatory_weight: float = 0.2,
    calibrator=None,
    confidence: str = "greedy",
) -> List[DoubtFeatures]:
    """Score many texts at once. See the module docstring for the features.

    ``confidence`` picks the per-entity confidence behind mean/min_conf and the
    doubt: ``"greedy"`` (default; the emitted entity's greedy-action
    probability) or ``"beam"`` (beam marginal, the pre-fix definition). A
    ``calibrator`` overrides both with the calibrated beam score.
    """
    if confidence not in ("greedy", "beam"):
        raise ValueError(f"Unknown confidence {confidence!r}; expected 'greedy' or 'beam'")
    out: List[DoubtFeatures] = []
    for doc, ents, margin, entropy in predict_with_confidence(
            model, texts, beam_width=beam_width, batch_size=batch_size, calibrator=calibrator,
            greedy_scores=confidence == "greedy" and calibrator is None):
        words = [t for t in doc if not (t.is_punct or t.is_space)]
        tagged = sum(1 for t in words if t.ent_type_)
        coverage = tagged / len(words) if words else 0.0
        key = "calibrated_score" if calibrator is not None else ("greedy_score" if confidence == "greedy" else "score")
        confs = [e.get(key, e["score"]) for e in ents]
        found = {e["label"] for e in ents}
        missing = tuple(lab for lab in mandatory if lab not in found)
        mean_conf = float(np.mean(confs)) if confs else 0.0
        out.append(DoubtFeatures(
            n_tokens=len(words),
            n_entities=len(ents),
            coverage=round(coverage, 4),
            mean_conf=round(mean_conf, 4),
            min_conf=round(float(min(confs)) if confs else 0.0, 4),
            margin=round(margin, 4),
            entropy=round(entropy, 4),
            missing=missing,
            doubt=round(doubt_score(coverage, mean_conf, len(ents), len(missing), len(mandatory),
                                    mandatory_weight), 4),
            entities=ents,
            greedy_in_beam=bool(doc.user_data.get("greedy_in_beam", True)),
            n_not_in_beam=sum(not e["in_beam"] for e in ents),
        ))
    return out


def score_records(model: EcommerceNERModel, records, text_field: str = "title", **kwargs) -> Dict[str, DoubtFeatures]:
    """``score_texts`` over ProductRecords, keyed by ASIN."""
    from ecommerce_ner.al_strategies import record_text
    recs = [r for r in records if record_text(r, text_field)]
    feats = score_texts(model, [record_text(r, text_field) for r in recs], **kwargs)
    return {r.parent_asin: f for r, f in zip(recs, feats)}


# ---------------------------------------------------------------------------
# Batch job: score the whole corpus once, cache to .npz
# ---------------------------------------------------------------------------

_CACHE_FIELDS = ("n_tokens", "n_entities", "coverage", "mean_conf", "min_conf", "margin", "entropy", "doubt")


def score_pool_csv(
    model: EcommerceNERModel,
    csv_path: Union[str, Path],
    out_path: Union[str, Path],
    limit: Optional[int] = None,
    text_field: str = "title",
    chunk_size: int = 2048,
    **kwargs,
) -> Dict[str, Any]:
    """Stream ``products.csv`` (no embeddings), score every record and cache.

    The ``.npz`` holds ``asins``, ``main_category``, ``rating_number`` and one
    array per ``DoubtFeatures`` scalar plus a ``missing_<LABEL>`` flag per
    mandatory label. Returns summary statistics.
    """
    from ecommerce_ner.al_strategies import record_text
    from ecommerce_ner.data_loader import AmazonProductsLoader

    cols: Dict[str, list] = {k: [] for k in ("asins", "main_category", "rating_number", *_CACHE_FIELDS)}
    mandatory = kwargs.get("mandatory", MANDATORY_LABELS)
    for lab in mandatory:
        cols[f"missing_{lab}"] = []

    def flush(buf):
        feats = score_texts(model, [record_text(r, text_field) for r in buf], **kwargs)
        for r, f in zip(buf, feats):
            cols["asins"].append(r.parent_asin)
            cols["main_category"].append(r.main_category)
            cols["rating_number"].append(r.rating_number or 0)
            for k in _CACHE_FIELDS:
                cols[k].append(getattr(f, k))
            for lab in mandatory:
                cols[f"missing_{lab}"].append(lab in f.missing)

    buf = []
    loader = AmazonProductsLoader(csv_path)
    for rec in loader.stream_records(limit=limit, load_embeddings=False):
        if not record_text(rec, text_field):
            continue
        buf.append(rec)
        if len(buf) >= chunk_size:
            flush(buf)
            buf = []
            logger.info(f"score_pool_csv: {len(cols['asins'])} records scored")
    if buf:
        flush(buf)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: np.asarray(v) for k, v in cols.items()})
    doubt = np.asarray(cols["doubt"], dtype=float)
    summary = {
        "n_records": len(doubt),
        "mean_doubt": round(float(doubt.mean()), 4) if doubt.size else 0.0,
        "no_entity_rate": round(float(np.mean(np.asarray(cols["n_entities"]) == 0)), 4) if doubt.size else 0.0,
        **{f"missing_{lab}_rate": round(float(np.mean(cols[f"missing_{lab}"])), 4) if doubt.size else 0.0
           for lab in mandatory},
        "path": str(out),
    }
    logger.info(f"score_pool_csv: {summary}")
    return summary


def load_pool_scores(path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Load a cache written by ``score_pool_csv``."""
    data = np.load(path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def top_uncertain_asins(scores: Dict[str, np.ndarray], n: int) -> List[str]:
    """ASINs of the ``n`` highest-doubt records in a pool-score cache (guide step 1)."""
    order = np.argsort(-scores["doubt"], kind="stable")[:n]
    return [str(a) for a in scores["asins"][order]]
