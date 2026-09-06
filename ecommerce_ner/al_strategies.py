"""Alternative active learning query strategies for the product pool.

Drop-in samplers to compare against the built-in uncertainty + 768d-diversity
hybrid (``EmbeddingStore.sample_active_learning_pool``):

``badge``
    BADGE — Batch Active Learning by Diverse Gradient Embeddings
    (Sener & Savarese, ICML 2018). For each candidate, compute the gradient of
    the NER loss with respect to the final scoring matrix, using the model's
    own prediction as the pseudo-label, then K-Means-cluster the gradient
    embeddings (k = batch size) and take the point farthest from its cluster
    centroid. Weights are never modified (no sgd / finish_update is called).

``margin``
    Beam-parse margin. Score each candidate by the gap between its top-2
    beam-parse posterior probabilities. A small margin means the model is
    torn between alternative segmentations -> high information value.

``committee``
    Query-by-committee. Disagreement between two saved checkpoints, measured
    as ``1 - entity F1`` over exact (char_span, label) matches. Works with
    any two ``ner_v_*`` versions already on disk.

``hybrid``
    The existing built-in sampler (model uncertainty + 768d embedding
    diversity), kept here so all strategies share one interface.

All samplers return ``ActiveLearningCandidate`` lists, so the standard queue
JSON export and Web Studio ingestion work unchanged. For every strategy
``combined_priority`` is the primary ranking score (higher = query first).
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from spacy.training import Example
from spacy.util import filter_spans

from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import ProductRecord
from ecommerce_ner.embeddings import ActiveLearningCandidate, EmbeddingStore
from ecommerce_ner.model import EcommerceNERModel

logger = logging.getLogger(__name__)

AL_STRATEGIES = ("hybrid", "badge", "margin", "committee")


def _clear_grads(model) -> None:
    """Zero all stored gradients on a thinc model (public API only).

    thinc 8.x only clears gradients as a side effect of
    ``Model.finish_update(optimizer)`` (the optimizer zeroes the grad
    in-place). BADGE capture never calls finish_update (weights must stay
    untouched), so stale gradients would otherwise accumulate across
    candidates.
    """
    for node in model.walk():
        for name in node.grad_names:
            if node.has_grad(name):
                node.set_grad(name, np.zeros_like(np.asarray(node.get_grad(name))))


def _records_texts(records: List[ProductRecord]) -> List[Tuple[int, ProductRecord, str]]:
    """Return (index, record, title) triples for records with a usable title."""
    out = []
    for i, rec in enumerate(records):
        title = (rec.title or "").strip()
        if len(title) >= 3:
            out.append((i, rec, title))
    return out


def _normalize(scores: np.ndarray) -> np.ndarray:
    """Min-max normalize a 1-D array to [0, 1] (0.5 when constant)."""
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return s
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-12:
        return np.full_like(s, 0.5)
    return (s - lo) / (hi - lo)


# ---------------------------------------------------------------------------
# BADGE: diverse gradient embeddings
# ---------------------------------------------------------------------------


class BadgeSampler:
    """BADGE batch active learning for spaCy NER.

    Gradient embeddings are computed w.r.t. the NER component's final scoring
    matrix (its last linear layer). The pseudo-label is the model's own
    greedy prediction (standard BADGE convention), and the gradient follows
    the exact state sequence the model takes during decoding — the same
    trajectory ``Parser.update`` optimizes. No parameters are modified.
    """

    def __init__(self, model: EcommerceNERModel):
        if model.nlp is None or "ner" not in model.nlp.pipe_names:
            raise ValueError("BadgeSampler requires a model with a trained 'ner' pipe.")
        self.model = model
        self.nlp = model.nlp
        self.ner = self.nlp.get_pipe("ner")
        self._score_layer = self.ner.model.layers[-1]

    def gradient_embedding(self, text: str) -> Tuple[Optional[np.ndarray], float, List[Dict[str, Any]]]:
        """Compute (flattened gradient vector, pseudo-loss, predicted entities) for one text.

        Returns ``(None, 0.0, [])`` for texts that tokenize to nothing.
        """
        doc = self.nlp.make_doc(text)
        if len(doc) == 0:
            return None, 0.0, []

        # Zero stale gradients so this capture is self-contained (thinc only
        # clears them inside finish_update(), which we never call).
        _clear_grads(self.ner.model)

        # Pseudo-label: the model's own prediction (NER pipe only — the NER
        # model carries its own feature extractor, other pipes are not needed).
        with self.nlp.select_pipes(enable=["ner"]):
            pred_doc = self.nlp(doc)
        ents = [
            {
                "text": ent.text,
                "label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
                "score": 1.0,
            }
            for ent in pred_doc.ents
        ]

        gold = self.nlp.make_doc(text)
        spans = []
        for ent in pred_doc.ents:
            span = gold.char_span(
                ent.start_char, ent.end_char, label=ent.label_, alignment_mode="contract"
            )
            if span is not None:
                spans.append(span)
        gold.ents = filter_spans(spans)

        example = Example(self.nlp.make_doc(text), gold)
        states, golds, _ = self.ner.moves.init_gold_batch([example])
        stepwise, backprop_tok2vec = self.ner.model.begin_update([example.predicted])
        # spaCy 3.8 quirk: the ParserStepModel created above carries a
        # hard-coded state-vector dropout (0.1, applied when is_train=True)
        # that is never wired to the pipeline's dropout config. Disable it so
        # gradient embeddings are deterministic/reproducible and measure the
        # model's true confidence instead of a single training-time noise
        # sample. This only affects the ephemeral stepwise object, not the
        # shared pipeline model.
        stepwise.attrs["dropout_rate"] = 0.0
        losses: Dict[str, float] = {}
        states_golds = list(zip(states, golds))
        while states_golds:
            states, golds = zip(*states_golds)
            scores, backprop = stepwise.begin_update(states)
            d_scores = self.ner.get_batch_loss(states, golds, scores, losses)
            backprop(d_scores)
            self.ner.transition_states(states, scores)
            states_golds = [(s, g) for (s, g) in zip(states, golds) if not s.is_final()]
        backprop_tok2vec(golds)
        stepwise.clear_memory()

        # NOTE: thinc 8.x ``get_gradients()`` maps param id -> (param, grad)
        # TUPLES; use get_grad() to read the gradient array itself.
        if not self._score_layer.has_grad("W"):
            return None, float(losses.get("ner", 0.0)), ents
        vec = np.asarray(self._score_layer.get_grad("W"), dtype=np.float32).ravel()
        return vec, float(losses.get("ner", 0.0)), ents

    def sample(
        self,
        records: List[ProductRecord],
        n_samples: int,
        random_state: int = 42,
    ) -> List[ActiveLearningCandidate]:
        """BADGE: cluster gradient embeddings, take each cluster's farthest point."""
        items = _records_texts(records)
        if not items:
            return []
        k = max(1, min(n_samples, len(items)))

        vecs: List[np.ndarray] = []
        losses: List[float] = []
        ents_per: Dict[int, List[Dict[str, Any]]] = {}
        valid: List[Tuple[int, ProductRecord, str]] = []
        for idx, rec, title in items:
            vec, loss, ents = self.gradient_embedding(title)
            if vec is None or not np.isfinite(vec).all():
                continue
            vecs.append(vec)
            losses.append(loss)
            ents_per[idx] = ents
            valid.append((idx, rec, title))

        if not valid:
            return []
        G = np.stack(vecs)
        if G.shape[1] == 0:
            return []

        kmeans = MiniBatchKMeans(
            n_clusters=k,
            random_state=random_state,
            batch_size=min(256, len(G)),
            n_init="auto",
        )
        labels = kmeans.fit_predict(G)
        centers = kmeans.cluster_centers_

        # Distance from each point to its own cluster centroid.
        dists = np.empty(len(G), dtype=np.float64)
        for i in range(len(G)):
            dists[i] = float(np.linalg.norm(G[i] - centers[labels[i]]))

        selected_positions: List[int] = []
        for cid in range(k):
            idxs = np.where(labels == cid)[0]
            if len(idxs) == 0:
                continue
            # Farthest from centroid = most informative representative.
            selected_positions.append(int(idxs[int(np.argmax(dists[idxs]))]))

        # Empty clusters (degenerate k-means): fill with farthest unselected.
        while len(selected_positions) < k:
            remaining = [i for i in range(len(G)) if i not in selected_positions]
            if not remaining:
                break
            selected_positions.append(int(remaining[int(np.argmax(dists[remaining]))]))

        # Rank by distance from centroid (higher = more informative).
        order = sorted(selected_positions, key=lambda i: dists[i], reverse=True)

        loss_norm = _normalize(np.array(losses))
        dist_norm = _normalize(dists)

        candidates = []
        for rank, pos in enumerate(order):
            idx, rec, title = valid[pos]
            candidates.append(
                ActiveLearningCandidate(
                    parent_asin=rec.parent_asin,
                    text=title,
                    brand=rec.brand,
                    category=rec.main_category,
                    uncertainty_score=round(float(loss_norm[pos]), 4),
                    diversity_score=round(float(dist_norm[pos]), 4),
                    combined_priority=round(float(dist_norm[pos]), 4),
                    model_predictions=ents_per.get(idx, []),
                    embedding=rec.embedding,
                )
            )
        return candidates


# ---------------------------------------------------------------------------
# Margin sampling via beam-parse confidence gap
# ---------------------------------------------------------------------------


class MarginSampler:
    """Beam-parse margin: top-1 minus top-2 beam parse posterior probability.

    A small margin means the model is uncertain about which segmentation is
    right, so the example is informative for human annotation.
    """

    def __init__(self, model: EcommerceNERModel, beam_width: int = 8):
        if model.nlp is None or "ner" not in model.nlp.pipe_names:
            raise ValueError("MarginSampler requires a model with a 'ner' pipe.")
        self.model = model
        self.nlp = model.nlp
        self.ner = self.nlp.get_pipe("ner")
        self.beam_width = max(2, int(beam_width))

    def margin(self, text: str) -> Tuple[float, List[Dict[str, Any]]]:
        """Return (margin, predicted entities). Margin in [0, 1], lower = less sure."""
        doc = self.nlp.make_doc(text)
        if len(doc) == 0:
            return 0.0, []
        # Greedy entities for pre-annotation.
        with self.nlp.select_pipes(enable=["ner"]):
            pred_doc = self.nlp(doc)
        ents = [
            {
                "text": ent.text,
                "label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
                "score": 1.0,
            }
            for ent in pred_doc.ents
        ]

        beams = self.ner.beam_parse([doc], beam_width=self.beam_width)
        parse_scores = sorted(
            (float(score) for score, _ in self.ner.moves.get_beam_parses(beams[0])),
            reverse=True,
        )
        if len(parse_scores) >= 2:
            margin = max(0.0, min(1.0, parse_scores[0] - parse_scores[1]))
        else:
            margin = 0.0
        return margin, ents

    def sample(
        self,
        records: List[ProductRecord],
        n_samples: int,
    ) -> List[ActiveLearningCandidate]:
        items = _records_texts(records)
        if not items:
            return []

        rows = []
        for idx, rec, title in items:
            margin, ents = self.margin(title)
            rows.append((idx, rec, title, margin, ents))

        margins = np.array([r[3] for r in rows], dtype=np.float64)
        inv_margin = _normalize(-margins)  # high = low margin = query first

        order = np.argsort(margins)  # most uncertain first
        candidates = []
        for pos in order[:n_samples]:
            idx, rec, title, margin, ents = rows[int(pos)]
            score = round(float(inv_margin[pos]), 4)
            candidates.append(
                ActiveLearningCandidate(
                    parent_asin=rec.parent_asin,
                    text=title,
                    brand=rec.brand,
                    category=rec.main_category,
                    uncertainty_score=score,
                    diversity_score=0.5,
                    combined_priority=score,
                    model_predictions=ents,
                    embedding=rec.embedding,
                )
            )
        return candidates


# ---------------------------------------------------------------------------
# Query-by-committee disagreement
# ---------------------------------------------------------------------------


class CommitteeSampler:
    """Disagreement between two checkpoints: 1 - entity F1 over (span, label)."""

    def __init__(self, model_a: EcommerceNERModel, model_b: EcommerceNERModel):
        self.model_a = model_a
        self.model_b = model_b
        if model_a.nlp is None or model_b.nlp is None:
            raise ValueError("CommitteeSampler requires two loaded models.")

    @staticmethod
    def _entity_set(nlp, text: str) -> set:
        with nlp.select_pipes(enable=["ner"]):
            doc = nlp(nlp.make_doc(text))
        return {(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents}

    def disagreement(self, text: str) -> Tuple[float, List[Dict[str, Any]]]:
        """Return (disagreement in [0,1], model A's entities for pre-annotation)."""
        doc_a = self.model_a.nlp.make_doc(text)
        if len(doc_a) == 0:
            return 0.0, []
        set_a = self._entity_set(self.model_a.nlp, text)
        set_b = self._entity_set(self.model_b.nlp, text)
        if not set_a and not set_b:
            return 0.0, []
        tp = len(set_a & set_b)
        precision = tp / len(set_a) if set_a else 0.0
        recall = tp / len(set_b) if set_b else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        with self.model_a.nlp.select_pipes(enable=["ner"]):
            pred_doc = self.model_a.nlp(doc_a)
        ents = [
            {
                "text": ent.text,
                "label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
                "score": 1.0,
            }
            for ent in pred_doc.ents
        ]
        return round(1.0 - f1, 4), ents

    def sample(
        self,
        records: List[ProductRecord],
        n_samples: int,
    ) -> List[ActiveLearningCandidate]:
        items = _records_texts(records)
        if not items:
            return []

        rows = []
        for idx, rec, title in items:
            disc, ents = self.disagreement(title)
            rows.append((idx, rec, title, disc, ents))

        order = np.argsort([r[3] for r in rows])[::-1]
        candidates = []
        for pos in order[:n_samples]:
            idx, rec, title, disc, ents = rows[int(pos)]
            candidates.append(
                ActiveLearningCandidate(
                    parent_asin=rec.parent_asin,
                    text=title,
                    brand=rec.brand,
                    category=rec.main_category,
                    uncertainty_score=round(float(disc), 4),
                    diversity_score=0.5,
                    combined_priority=round(float(disc), 4),
                    model_predictions=ents,
                    embedding=rec.embedding,
                )
            )
        return candidates


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------


def sample_candidates(
    strategy: str,
    model: EcommerceNERModel,
    records: List[ProductRecord],
    n_samples: int,
    *,
    model_b: Optional[EcommerceNERModel] = None,
    config: Optional[PipelineConfig] = None,
    **kwargs,
) -> List[ActiveLearningCandidate]:
    """Run one active learning strategy and return ranked candidates.

    Args:
        strategy: One of ``AL_STRATEGIES`` (hybrid | badge | margin | committee).
        model:    Primary model to score with.
        records:  Unlabeled product records to query from.
        n_samples: Batch size (annotation budget).
        model_b:  Second checkpoint, required for ``committee``.
        config:   Optional pipeline config (unused by badge/margin/committee
                  today, kept for interface stability).
        **kwargs: ``hybrid`` accepts ``uncertainty_weight`` / ``diversity_weight``;
                  ``badge`` accepts ``random_state``; ``margin`` accepts ``beam_width``.
    """
    if strategy not in AL_STRATEGIES:
        raise ValueError(f"Unknown AL strategy {strategy!r}. Expected one of {AL_STRATEGIES}.")

    if strategy == "hybrid":
        store = EmbeddingStore(records)
        return store.sample_active_learning_pool(
            model=model,
            n_samples=n_samples,
            uncertainty_weight=kwargs.get("uncertainty_weight", 0.6),
            diversity_weight=kwargs.get("diversity_weight", 0.4),
        )
    if strategy == "badge":
        return BadgeSampler(model).sample(
            records, n_samples=n_samples, random_state=kwargs.get("random_state", 42)
        )
    if strategy == "margin":
        return MarginSampler(model, beam_width=kwargs.get("beam_width", 8)).sample(
            records, n_samples=n_samples
        )
    if strategy == "committee":
        if model_b is None:
            raise ValueError("The 'committee' strategy requires model_b (a second checkpoint).")
        return CommitteeSampler(model, model_b).sample(records, n_samples=n_samples)
    raise ValueError(f"Unknown AL strategy {strategy!r}.")
