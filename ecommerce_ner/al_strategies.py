"""Active learning query strategies for the product pool.

Drop-in samplers to compare against the built-in uncertainty + 768d-diversity
hybrid (``EmbeddingStore.sample_active_learning_pool``). All return
``ActiveLearningCandidate`` lists (``combined_priority`` = primary ranking
score, higher = query first), so the queue JSON export and Web Studio
ingestion work unchanged.

``hybrid``
    The original sampler: K-Means pre-filter of the whole store (3x budget),
    then 0.6 * uncertainty + 0.4 * (1 - cosine to the global centroid).
``random``
    Uniform sample -- the lower bound.
``uncertainty``
    Top-B by the doubt score (AL guide step 1; ``uncertainty.doubt_score``,
    including the missing-mandatory-entity term).
``uncertainty-cluster``
    The AL guide's order, i.e. Zhdanov (2019) diverse mini-batch AL: keep the
    top-N most uncertain, K-Means (k-means++ init) with K = B on their 768-d
    embeddings, take the item nearest each centroid.
``badge``
    Gradient embeddings (Ash et al., ICLR 2020, "Deep Batch Active Learning
    by Diverse, Uncertain Gradient Lower Bounds"): the gradient of the NER
    loss w.r.t. the final scoring matrix, with the model's own prediction as
    the pseudo-label. This variant K-Means-clusters them (k = B) and takes the
    point farthest from each centroid.
``badge-kmeanspp``
    Faithful BADGE: the same gradient embeddings, selected by k-means++
    *seeding* (first point = largest gradient norm, then D^2 sampling).
``margin``
    Beam-parse margin: gap between the top-2 beam parse probabilities.
``committee``
    Query-by-committee: 1 - entity F1 between two checkpoints.
``coreset``
    Core-set (Sener & Savarese, ICLR 2018): greedy k-center on the 768-d
    embeddings, starting from the already-labelled set when given.
``neyman``
    Budget split across categories by Neyman allocation (``strata.py``),
    top-doubt items within each stratum.
``ltr``
    Online learning to rank with top-k feedback (Chaudhuri & Tewari 2017,
    Algorithm 2) over doubt features + embedding PCA: learns which item
    features predict useful labels. Stateful -- call ``feedback()`` with the
    per-item relevance (e.g. number of corrections) after labelling.
"""

import json
import logging
from pathlib import Path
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

AL_STRATEGIES = (
    "hybrid", "badge", "margin", "committee",
    "random", "uncertainty", "uncertainty-cluster", "badge-kmeanspp", "coreset", "neyman", "ltr",
)
TEXT_FIELDS = ("title", "full")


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


def record_text(rec: ProductRecord, text_field: str = "title") -> str:
    """The text a strategy scores: the title, or title + features + description."""
    if text_field == "full":
        return (rec.full_text or "").strip()
    if text_field != "title":
        raise ValueError(f"Unknown text_field {text_field!r}; expected one of {TEXT_FIELDS}")
    return (rec.title or "").strip()


def _records_texts(records: List[ProductRecord], text_field: str = "title") -> List[Tuple[int, ProductRecord, str]]:
    """Return (index, record, text) triples for records with a usable text."""
    out = []
    for i, rec in enumerate(records):
        text = record_text(rec, text_field)
        if len(text) >= 3:
            out.append((i, rec, text))
    return out


def _candidate(rec: ProductRecord, text: str, uncertainty: float, diversity: float,
               priority: float, ents: List[Dict[str, Any]]) -> ActiveLearningCandidate:
    return ActiveLearningCandidate(
        parent_asin=rec.parent_asin,
        text=text,
        brand=rec.brand,
        category=rec.main_category,
        uncertainty_score=round(float(uncertainty), 4),
        diversity_score=round(float(diversity), 4),
        combined_priority=round(float(priority), 4),
        model_predictions=ents,
        embedding=rec.embedding,
    )


def _unit_embeddings(records: List[ProductRecord]) -> Tuple[np.ndarray, np.ndarray]:
    """(L2-normalised embedding matrix, bool mask of records that have one)."""
    dim = next((len(r.embedding) for r in records if r.embedding is not None), 768)
    mask = np.array([r.embedding is not None and len(r.embedding) == dim for r in records], dtype=bool)
    X = np.zeros((len(records), dim), dtype=np.float32)
    for i, r in enumerate(records):
        if mask[i]:
            X[i] = r.embedding
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return X / norms, mask


def kmeanspp_seeding(X: np.ndarray, k: int, rng: np.random.Generator) -> List[int]:
    """k-means++ seeding as BADGE uses it: the first index is the largest-norm
    row, each next one is drawn with probability proportional to its squared
    distance to the nearest chosen row."""
    n = len(X)
    k = min(k, n)
    if k <= 0:
        return []
    chosen = [int(np.argmax(np.einsum("ij,ij->i", X, X)))]
    d2 = np.einsum("ij,ij->i", X - X[chosen[0]], X - X[chosen[0]])
    while len(chosen) < k:
        total = d2.sum()
        if total <= 1e-12:  # all remaining points coincide with a centre
            rest = [i for i in range(n) if i not in set(chosen)]
            chosen.extend(int(i) for i in rng.permutation(rest)[: k - len(chosen)])
            break
        nxt = int(rng.choice(n, p=d2 / total))
        chosen.append(nxt)
        diff = X - X[nxt]
        d2 = np.minimum(d2, np.einsum("ij,ij->i", diff, diff))
    return chosen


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
        selection: str = "farthest",
        text_field: str = "title",
    ) -> List[ActiveLearningCandidate]:
        """Select a batch from gradient embeddings.

        ``selection="farthest"``: K-Means (k = batch), each cluster's farthest point.
        ``selection="kmeanspp"``: k-means++ seeding (Ash et al. 2020, faithful BADGE).
        """
        if selection not in ("farthest", "kmeanspp"):
            raise ValueError(f"Unknown BADGE selection {selection!r} (farthest | kmeanspp)")
        items = _records_texts(records, text_field)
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
        loss_norm = _normalize(np.array(losses))

        if selection == "kmeanspp":
            chosen = kmeanspp_seeding(G.astype(np.float64), k, np.random.default_rng(random_state))
            norms = np.linalg.norm(G, axis=1)
            norm_norm = _normalize(norms)
            # Seeding order is the selection order: the first seeds are the
            # largest / most spread-out gradients.
            return [
                _candidate(valid[pos][1], valid[pos][2], loss_norm[pos], norm_norm[pos],
                           1.0 - rank / max(len(chosen), 1), ents_per.get(valid[pos][0], []))
                for rank, pos in enumerate(chosen)
            ]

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
        text_field: str = "title",
    ) -> List[ActiveLearningCandidate]:
        items = _records_texts(records, text_field)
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
        text_field: str = "title",
    ) -> List[ActiveLearningCandidate]:
        items = _records_texts(records, text_field)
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
# Random, uncertainty-only and the guide's uncertainty -> cluster order
# ---------------------------------------------------------------------------


def _predictions(model: Optional[EcommerceNERModel], texts: List[str]) -> List[List[Dict[str, Any]]]:
    """Greedy entities for pre-annotation (cheap; no beam)."""
    if model is None or model.nlp is None or not texts:
        return [[] for _ in texts]
    from ecommerce_ner.uncertainty import predict_with_confidence
    return [ents for _, ents, _, _ in predict_with_confidence(model, texts, beam_width=1)]


class RandomSampler:
    """Uniform random batch (the lower-bound arm)."""

    def __init__(self, model: Optional[EcommerceNERModel] = None, random_state: int = 42):
        self.model = model
        self.rng = np.random.default_rng(random_state)

    def sample(self, records: List[ProductRecord], n_samples: int,
               text_field: str = "title") -> List[ActiveLearningCandidate]:
        items = _records_texts(records, text_field)
        if not items:
            return []
        picks = self.rng.permutation(len(items))[: min(n_samples, len(items))]
        chosen = [items[int(p)] for p in picks]
        ents = _predictions(self.model, [t for _, _, t in chosen])
        n = max(len(chosen), 1)
        return [_candidate(rec, text, 0.5, 0.5, 1.0 - r / n, e)
                for r, ((_, rec, text), e) in enumerate(zip(chosen, ents))]


class UncertaintySampler:
    """Top-B by doubt score (AL guide step 1). ``scores`` may carry
    precomputed ``DoubtFeatures`` keyed by ASIN (e.g. from one pool scoring
    pass shared by several arms); missing ones are computed."""

    def __init__(self, model: EcommerceNERModel, beam_width: int = 4, mandatory_weight: float = 0.2):
        if model.nlp is None or "ner" not in model.nlp.pipe_names:
            raise ValueError("Uncertainty sampling requires a model with a 'ner' pipe.")
        self.model = model
        self.beam_width = beam_width
        self.mandatory_weight = mandatory_weight

    def score(self, items: List[Tuple[int, ProductRecord, str]], scores: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from ecommerce_ner.uncertainty import score_texts
        out = dict(scores or {})
        todo = [(rec, text) for _, rec, text in items if rec.parent_asin not in out]
        if todo:
            feats = score_texts(self.model, [t for _, t in todo], beam_width=self.beam_width,
                                mandatory_weight=self.mandatory_weight)
            out.update({rec.parent_asin: f for (rec, _), f in zip(todo, feats)})
        return out

    def ranked(self, records, text_field="title", scores=None):
        items = _records_texts(records, text_field)
        scores = self.score(items, scores)
        items.sort(key=lambda it: -scores[it[1].parent_asin].doubt)
        return items, scores

    def sample(self, records: List[ProductRecord], n_samples: int, text_field: str = "title",
               scores: Optional[Dict[str, Any]] = None) -> List[ActiveLearningCandidate]:
        items, scores = self.ranked(records, text_field, scores)
        out = []
        for _, rec, text in items[:n_samples]:
            f = scores[rec.parent_asin]
            out.append(_candidate(rec, text, f.doubt, 0.5, f.doubt, f.entities))
        return out


class UncertaintyClusterSampler(UncertaintySampler):
    """AL guide steps 1-2 in the guide's order (Zhdanov 2019).

    Keep the top ``top_n`` (default ``top_factor`` x B) most uncertain items,
    run K-Means with k-means++ initialisation and K = B on their L2-normalised
    768-d embeddings, weighting each item by its informativeness (doubt) as
    Zhdanov (2019) does, and take the member nearest each (weighted) centroid.
    Items without an embedding only fill a shortfall, in doubt order.
    """

    def __init__(self, model: EcommerceNERModel, top_n: Optional[int] = None, top_factor: int = 20,
                 random_state: int = 42, **kwargs):
        super().__init__(model, **kwargs)
        self.top_n = top_n
        self.top_factor = top_factor
        self.random_state = random_state

    def sample(self, records: List[ProductRecord], n_samples: int, text_field: str = "title",
               scores: Optional[Dict[str, Any]] = None) -> List[ActiveLearningCandidate]:
        from sklearn.cluster import KMeans

        items, scores = self.ranked(records, text_field, scores)
        if not items or n_samples <= 0:
            return []
        n_top = min(len(items), max(n_samples, self.top_n or self.top_factor * n_samples))
        top = items[:n_top]
        X, mask = _unit_embeddings([rec for _, rec, _ in top])
        with_emb = np.where(mask)[0]
        chosen: List[int] = []
        dist_of: Dict[int, float] = {}
        if len(with_emb) <= n_samples:
            chosen = [int(i) for i in with_emb]
        else:
            weight = np.array([scores[top[i][1].parent_asin].doubt for i in with_emb], dtype=float)
            km = KMeans(n_clusters=n_samples, init="k-means++", n_init=3, random_state=self.random_state).fit(
                X[with_emb], sample_weight=np.maximum(weight, 1e-6))  # all-zero weights would break k-means++
            d = np.linalg.norm(X[with_emb] - km.cluster_centers_[km.labels_], axis=1)
            for c in range(n_samples):
                members = np.where(km.labels_ == c)[0]
                if len(members):
                    j = members[int(np.argmin(d[members]))]
                    chosen.append(int(with_emb[j]))
                    dist_of[int(with_emb[j])] = float(d[j])
        for i in range(len(top)):  # fill empty clusters / missing embeddings by doubt
            if len(chosen) >= n_samples:
                break
            if i not in chosen:
                chosen.append(i)
        chosen.sort(key=lambda i: -scores[top[i][1].parent_asin].doubt)
        out = []
        for i in chosen[:n_samples]:
            _, rec, text = top[i]
            f = scores[rec.parent_asin]
            out.append(_candidate(rec, text, f.doubt, 1.0 - min(dist_of.get(i, 1.0), 1.0), f.doubt, f.entities))
        return out


# ---------------------------------------------------------------------------
# Core-set: greedy k-center on embeddings
# ---------------------------------------------------------------------------


class CoreSetSampler:
    """Greedy k-center (Sener & Savarese, ICLR 2018) on L2-normalised embeddings.

    Each step adds the pool point farthest from its nearest centre; the
    centres start as ``labeled_embeddings`` (the already-labelled set) when
    given, else as a random pool point.
    """

    def __init__(self, model: Optional[EcommerceNERModel] = None, random_state: int = 42):
        self.model = model
        self.rng = np.random.default_rng(random_state)

    def sample(self, records: List[ProductRecord], n_samples: int, text_field: str = "title",
               labeled_embeddings: Optional[np.ndarray] = None) -> List[ActiveLearningCandidate]:
        items = [it for it in _records_texts(records, text_field) if it[1].embedding is not None]
        if not items or n_samples <= 0:
            return []
        X, _ = _unit_embeddings([rec for _, rec, _ in items])
        if labeled_embeddings is not None and len(labeled_embeddings):
            L = np.asarray(labeled_embeddings, dtype=np.float32)
            L = L / np.maximum(np.linalg.norm(L, axis=1, keepdims=True), 1e-12)
            min_d = np.full(len(X), np.inf)
            for lo in range(0, len(L), 1024):  # (pool x labelled) in chunks
                sims = X @ L[lo: lo + 1024].T
                min_d = np.minimum(min_d, np.sqrt(np.maximum(2.0 - 2.0 * sims, 0.0)).min(axis=1))
            chosen: List[int] = []
        else:
            first = int(self.rng.integers(len(X)))
            chosen = [first]
            min_d = np.sqrt(np.maximum(2.0 - 2.0 * (X @ X[first]), 0.0))
        radius: List[float] = [float("nan")] * len(chosen)
        while len(chosen) < min(n_samples, len(X)):
            nxt = int(np.argmax(min_d))
            radius.append(float(min_d[nxt]))
            chosen.append(nxt)
            min_d = np.minimum(min_d, np.sqrt(np.maximum(2.0 - 2.0 * (X @ X[nxt]), 0.0)))
            min_d[chosen] = -1.0
        ents = _predictions(self.model, [items[i][2] for i in chosen])
        rad = np.nan_to_num(np.array(radius), nan=float(np.nanmax(radius)) if len(radius) > 1 else 1.0)
        rad_norm = _normalize(rad) if len(rad) else rad
        return [_candidate(items[i][1], items[i][2], 0.5, rad_norm[r], rad_norm[r], ents[r])
                for r, i in enumerate(chosen)]


# ---------------------------------------------------------------------------
# Neyman-stratified: category budgets, uncertainty within each stratum
# ---------------------------------------------------------------------------


class NeymanSampler(UncertaintySampler):
    """Split the batch across category strata by Neyman allocation, then pick
    within each stratum by doubt (``within="uncertainty"``) or by the guide's
    uncertainty -> cluster order (``within="uncertainty-cluster"``).

    ``observed_error`` (stratum -> error rate on items labelled so far) is
    blended into S_h. The last allocation is kept in ``last_allocation``.
    """

    def __init__(self, model: EcommerceNERModel, min_stratum_size: int = 20, spread: str = "bernoulli",
                 within: str = "uncertainty", observed_error: Optional[Dict[str, float]] = None,
                 min_per_stratum: int = 1, random_state: int = 42, **kwargs):
        super().__init__(model, **kwargs)
        if within not in ("uncertainty", "uncertainty-cluster"):
            raise ValueError(f"Unknown within-stratum strategy {within!r}")
        self.min_stratum_size = min_stratum_size
        self.spread = spread
        self.within = within
        self.observed_error = observed_error
        self.min_per_stratum = min_per_stratum
        self.random_state = random_state
        self.last_allocation: Dict[str, int] = {}
        self.last_spreads: Dict[str, float] = {}

    def sample(self, records: List[ProductRecord], n_samples: int, text_field: str = "title",
               scores: Optional[Dict[str, Any]] = None) -> List[ActiveLearningCandidate]:
        from ecommerce_ner.strata import build_strata, neyman_allocation, stratum_spreads

        items, scores = self.ranked(records, text_field, scores)
        if not items:
            return []
        strata = build_strata([rec.main_category for _, rec, _ in items], self.min_stratum_size)
        doubt = [scores[rec.parent_asin].doubt for _, rec, _ in items]
        spreads = stratum_spreads(strata, doubt, self.spread, self.observed_error)
        sizes: Dict[str, int] = {}
        for h in strata:
            sizes[h] = sizes.get(h, 0) + 1
        alloc = neyman_allocation(sizes, spreads, n_samples, self.min_per_stratum)
        self.last_allocation, self.last_spreads = alloc, spreads

        out: List[ActiveLearningCandidate] = []
        for h, n_h in alloc.items():
            if n_h <= 0:
                continue
            members = [rec for (_, rec, _), s in zip(items, strata) if s == h]
            if self.within == "uncertainty-cluster":
                sub = UncertaintyClusterSampler(self.model, random_state=self.random_state,
                                                beam_width=self.beam_width, mandatory_weight=self.mandatory_weight)
                out.extend(sub.sample(members, n_h, text_field, scores))
            else:
                out.extend(UncertaintySampler.sample(self, members, n_h, text_field, scores))
        out.sort(key=lambda c: -c.combined_priority)
        return out


# ---------------------------------------------------------------------------
# Online learning to rank with top-k feedback as a pool sampler
# ---------------------------------------------------------------------------


def count_corrections(predicted: List[Any], gold: List[Any]) -> int:
    """Spans an annotator had to add or remove: |pred symmetric-difference gold|
    over exact (start_char, end_char, label). The LTR relevance signal."""
    def key(e):
        if isinstance(e, dict):
            return (int(e.get("start_char", e.get("start"))), int(e.get("end_char", e.get("end"))), str(e["label"]))
        return (int(e[0]), int(e[1]), str(e[2]))
    return len({key(e) for e in predicted} ^ {key(e) for e in gold})


class OnlineLTRSampler:
    """Algorithm 2 of Chaudhuri & Tewari (2017) as a batch AL sampler.

    A batch of B labels is played as ceil(B / k) LTR rounds. Each round draws
    a slate of ``slate_size`` unselected pool items, ranks it with the linear
    scorer w (argsort(Xw) with probability 1 - gamma_t, else a uniformly
    random list), and sends its top-k to the annotator. Context features are
    ``DoubtFeatures.vector()`` plus the first ``n_pca`` principal components of
    the 768-d embeddings (fitted on the first pool seen). Labels arrive after
    the whole batch, so feedback is delayed: ``feedback()`` replays the
    rounds in order, each with its own t, feeding exactly the top-k
    relevances (``min(relevance, max_relevance)``) -- a check asserts no more
    is revealed. Relevance is typically ``count_corrections(pred, gold)``.
    """

    def __init__(self, model: EcommerceNERModel, surrogate: str = "squared", k: Optional[int] = None,
                 slate_size: int = 20, n_pca: int = 8, eta0: float = 0.01, gamma0: float = 0.1,
                 radius: float = 10.0, max_relevance: float = 3.0, practical_denominator: bool = True,
                 beam_width: int = 4, mandatory_weight: float = 0.2, random_state: int = 42):
        from ecommerce_ner.online_ltr import MIN_FEEDBACK
        self.model = model
        self.surrogate = surrogate
        self.k = k if k is not None else MIN_FEEDBACK[surrogate]
        self.slate_size = max(slate_size, self.k)
        self.n_pca = n_pca
        self.eta0, self.gamma0, self.radius = eta0, gamma0, radius
        self.max_relevance = max_relevance
        self.practical_denominator = practical_denominator
        self.scorer = UncertaintySampler(model, beam_width=beam_width, mandatory_weight=mandatory_weight)
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.ranker = None
        self._pca_mean: Optional[np.ndarray] = None
        self._pca_components: Optional[np.ndarray] = None
        self._pending: List[Tuple[tuple, int, List[str]]] = []
        self.n_feedback_rounds = 0

    def set_model(self, model: EcommerceNERModel) -> None:
        self.model = model
        self.scorer.model = model

    def _make_ranker(self, d: int):
        from ecommerce_ner.online_ltr import ContextualTopKRanker
        eta0, gamma0 = self.eta0, self.gamma0
        return ContextualTopKRanker(
            d=d, surrogate=self.surrogate, k=self.k, radius=self.radius,
            eta=lambda t: eta0 / t ** (2 / 3), gamma=lambda t: min(gamma0 / t ** (1 / 3), 0.49),
            practical_denominator=self.practical_denominator, random_state=self.random_state)

    def features(self, items, scores) -> np.ndarray:
        base = np.stack([scores[rec.parent_asin].vector() for _, rec, _ in items])
        if self.n_pca <= 0:
            return base
        X, mask = _unit_embeddings([rec for _, rec, _ in items])
        if self._pca_components is None:
            fit = X[mask] if mask.any() else X
            self._pca_mean = fit.mean(axis=0)
            _, _, vt = np.linalg.svd(fit - self._pca_mean, full_matrices=False)
            self._pca_components = vt[: self.n_pca]
        Z = (X - self._pca_mean) @ self._pca_components.T
        Z[~mask] = 0.0
        return np.hstack([base, Z / max(float(np.abs(Z).max()), 1e-6)])

    def sample(self, records: List[ProductRecord], n_samples: int, text_field: str = "title",
               scores: Optional[Dict[str, Any]] = None) -> List[ActiveLearningCandidate]:
        if self._pending:
            raise RuntimeError("feedback() for the previous batch is still pending")
        items = _records_texts(records, text_field)
        if not items:
            return []
        scores = self.scorer.score(items, scores)
        X = self.features(items, scores)
        if self.ranker is None:
            self.ranker = self._make_ranker(X.shape[1])
        remaining = np.arange(len(items))
        out: List[ActiveLearningCandidate] = []
        while len(out) < n_samples and len(remaining):
            slate = self.rng.choice(remaining, size=min(self.slate_size, len(remaining)), replace=False)
            sigma = self.ranker.rank(X[slate])
            pending, self.ranker._pending = self.ranker._pending, None  # delayed feedback
            top = [int(slate[j]) for j in sigma[: self.k]]
            s = X[slate] @ self.ranker.w
            self._pending.append((pending, self.ranker.t, [items[i][1].parent_asin for i in top]))
            for rank, i in enumerate(top):
                if len(out) >= n_samples:
                    break
                _, rec, text = items[i]
                f = scores[rec.parent_asin]
                out.append(_candidate(rec, text, f.doubt, 0.5, float(s[sigma[rank]]), f.entities))
            remaining = remaining[~np.isin(remaining, top)]
        return out

    def feedback(self, relevance: Dict[str, float]) -> int:
        """Replay the pending rounds with their revealed top-k relevances.

        Rounds whose items were not all labelled are dropped (no partial
        feedback). Returns the number of rounds used.
        """
        used = 0
        t_now = self.ranker.t if self.ranker is not None else 0
        for pending, t, asins in self._pending:
            if len(asins) < self.k or any(a not in relevance for a in asins):
                continue
            rel = [min(float(relevance[a]), self.max_relevance) for a in asins]
            assert len(rel) == self.k, "top-k feedback check: learner may only see k relevances"
            # Delayed OGD: every round of the batch was played with the same w, but the
            # gradient must be taken at the CURRENT w, otherwise ceil(B/k) steps all use
            # the stale scores and overshoot (w flipped sign every AL round). sigma,
            # sigma_det and gamma stay as played: they define the importance weights.
            X, _, sigma_det, sigma, gamma = pending
            self.ranker._pending, self.ranker.t = (X, X @ self.ranker.w, sigma_det, sigma, gamma), t
            self.ranker.observe(rel)
            used += 1
        if self.ranker is not None:
            self.ranker.t = t_now
        self._pending = []
        self.n_feedback_rounds += used
        return used

    @property
    def pending_asins(self) -> List[str]:
        return [a for _, _, asins in self._pending for a in asins]

    def state_dict(self) -> Dict[str, Any]:
        """JSON-serialisable state, including rounds still awaiting feedback."""
        pending = [{"X": p[0].tolist(), "s": p[1].tolist(), "sigma_det": p[2].tolist(), "sigma": p[3].tolist(),
                    "gamma": float(p[4]), "t": t, "asins": asins} for p, t, asins in self._pending]
        return {"w": self.ranker.w.tolist() if self.ranker is not None else None,
                "t": self.ranker.t if self.ranker is not None else 0,
                "pca_mean": None if self._pca_mean is None else self._pca_mean.tolist(),
                "pca_components": None if self._pca_components is None else self._pca_components.tolist(),
                "n_feedback_rounds": self.n_feedback_rounds,
                "pending": pending,
                "config": {"surrogate": self.surrogate, "k": self.k, "slate_size": self.slate_size,
                           "n_pca": self.n_pca, "eta0": self.eta0, "gamma0": self.gamma0, "radius": self.radius,
                           "max_relevance": self.max_relevance,
                           "practical_denominator": self.practical_denominator,
                           "beam_width": self.scorer.beam_width, "mandatory_weight": self.scorer.mandatory_weight,
                           "random_state": self.random_state},
                # RNG streams continue across save/load instead of restarting from random_state.
                "rng_state": self.rng.bit_generator.state,
                "ranker_rng_state": (self.ranker.rng.bit_generator.state
                                     if self.ranker is not None and hasattr(self.ranker, "rng") else None)}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if state.get("pca_components") is not None:
            self._pca_mean = np.asarray(state["pca_mean"], dtype=np.float32)
            self._pca_components = np.asarray(state["pca_components"], dtype=np.float32)
        if state.get("rng_state") is not None:
            self.rng.bit_generator.state = state["rng_state"]
        if state.get("w") is not None:
            self.ranker = self._make_ranker(len(state["w"]))
            self.ranker.w = np.asarray(state["w"], dtype=float)
            self.ranker.t = int(state.get("t", 0))
            if state.get("ranker_rng_state") is not None and hasattr(self.ranker, "rng"):
                self.ranker.rng.bit_generator.state = state["ranker_rng_state"]
        self.n_feedback_rounds = int(state.get("n_feedback_rounds", 0))
        self._pending = [((np.asarray(p["X"]), np.asarray(p["s"]), np.asarray(p["sigma_det"], dtype=np.int64),
                           np.asarray(p["sigma"], dtype=np.int64), p["gamma"]), p["t"], list(p["asins"]))
                         for p in state.get("pending", [])]

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.state_dict()), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Union[str, Path], model: EcommerceNERModel, **kwargs) -> "OnlineLTRSampler":
        """Restore a sampler (constructor settings come from the saved config unless overridden)."""
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = {**state.get("config", {}), **kwargs}
        sampler = cls(model, **cfg)
        sampler.load_state_dict(state)
        return sampler


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------


class _SeededEmbeddingStore(EmbeddingStore):
    """EmbeddingStore whose diversity pre-filter (MiniBatchKMeans) uses the
    caller's ``random_state`` instead of the fixed default 42, so the hybrid
    arm's own randomness varies across seeds / rounds like every other arm's."""

    def __init__(self, records: List[ProductRecord], random_state: int = 42, **kwargs):
        super().__init__(records, **kwargs)
        self.random_state = random_state

    def sample_diversity(self, n_samples: int = 50, random_state: Optional[int] = None) -> List[ProductRecord]:
        return super().sample_diversity(n_samples, self.random_state if random_state is None else random_state)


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
        strategy: One of ``AL_STRATEGIES``.
        model:    Primary model to score with.
        records:  Unlabeled product records to query from.
        n_samples: Batch size (annotation budget).
        model_b:  Second checkpoint, required for ``committee``.
        config:   Optional pipeline config (kept for interface stability).
        **kwargs: ``text_field`` ("title" | "full"; hybrid accepts "title" only);
                  ``hybrid``: ``uncertainty_weight`` / ``diversity_weight``;
                  ``hybrid`` / ``badge`` / ``badge-kmeanspp`` / ``random`` / ``coreset`` /
                  ``uncertainty-cluster`` / ``neyman``: ``random_state``;
                  ``margin``: ``beam_width``; ``uncertainty`` /
                  ``uncertainty-cluster`` / ``neyman``: ``scores``
                  (precomputed DoubtFeatures by ASIN), ``beam_width``,
                  ``mandatory_weight``; ``uncertainty-cluster``: ``top_factor``,
                  ``top_n``; ``coreset``: ``labeled_embeddings``; ``neyman``:
                  ``within``, ``observed_error``, ``min_stratum_size``,
                  ``spread`` ("bernoulli" | "std"), ``min_per_stratum``;
                  ``ltr``: ``ltr_sampler`` (a stateful ``OnlineLTRSampler`` to
                  reuse across rounds) or its constructor kwargs.
    """
    if strategy not in AL_STRATEGIES:
        raise ValueError(f"Unknown AL strategy {strategy!r}. Expected one of {AL_STRATEGIES}.")
    text_field = kwargs.get("text_field", "title")
    seed = kwargs.get("random_state", 42)
    unc_kw = {k: kwargs[k] for k in ("beam_width", "mandatory_weight") if k in kwargs}

    if strategy == "hybrid":
        if text_field != "title":
            raise ValueError("The 'hybrid' strategy scores titles only (EmbeddingStore.calculate_uncertainty); "
                             f"text_field={text_field!r} is not supported")
        store = _SeededEmbeddingStore(records, random_state=seed)
        return store.sample_active_learning_pool(
            model=model,
            n_samples=n_samples,
            uncertainty_weight=kwargs.get("uncertainty_weight", 0.6),
            diversity_weight=kwargs.get("diversity_weight", 0.4),
        )
    if strategy in ("badge", "badge-kmeanspp"):
        return BadgeSampler(model).sample(
            records, n_samples=n_samples, random_state=seed, text_field=text_field,
            selection="kmeanspp" if strategy == "badge-kmeanspp" else "farthest",
        )
    if strategy == "margin":
        return MarginSampler(model, beam_width=kwargs.get("beam_width", 8)).sample(
            records, n_samples=n_samples, text_field=text_field
        )
    if strategy == "committee":
        if model_b is None:
            raise ValueError("The 'committee' strategy requires model_b (a second checkpoint).")
        return CommitteeSampler(model, model_b).sample(records, n_samples=n_samples, text_field=text_field)
    if strategy == "random":
        return RandomSampler(model, random_state=seed).sample(records, n_samples, text_field=text_field)
    if strategy == "uncertainty":
        return UncertaintySampler(model, **unc_kw).sample(records, n_samples, text_field, kwargs.get("scores"))
    if strategy == "uncertainty-cluster":
        return UncertaintyClusterSampler(
            model, top_n=kwargs.get("top_n"), top_factor=kwargs.get("top_factor", 20), random_state=seed, **unc_kw,
        ).sample(records, n_samples, text_field, kwargs.get("scores"))
    if strategy == "coreset":
        return CoreSetSampler(model, random_state=seed).sample(
            records, n_samples, text_field, labeled_embeddings=kwargs.get("labeled_embeddings"))
    if strategy == "neyman":
        return NeymanSampler(
            model, within=kwargs.get("within", "uncertainty"), observed_error=kwargs.get("observed_error"),
            min_stratum_size=kwargs.get("min_stratum_size", 20), spread=kwargs.get("spread", "bernoulli"),
            min_per_stratum=kwargs.get("min_per_stratum", 1), random_state=seed, **unc_kw,
        ).sample(records, n_samples, text_field, kwargs.get("scores"))
    if strategy == "ltr":
        sampler = kwargs.get("ltr_sampler")
        if sampler is None:
            ltr_kw = {k: kwargs[k] for k in ("surrogate", "k", "slate_size", "n_pca", "eta0", "gamma0",
                                              "max_relevance", "practical_denominator") if k in kwargs}
            sampler = OnlineLTRSampler(model, random_state=seed, **ltr_kw, **unc_kw)
        else:
            sampler.set_model(model)
        return sampler.sample(records, n_samples, text_field, kwargs.get("scores"))
    raise ValueError(f"Unknown AL strategy {strategy!r}.")
