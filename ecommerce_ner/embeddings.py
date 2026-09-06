"""Embedding indexing and active learning sampling strategies for Amazon products."""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import cosine_similarity

from ecommerce_ner.data_loader import ProductRecord
from ecommerce_ner.model import EcommerceNERModel

logger = logging.getLogger(__name__)


@dataclass
class ActiveLearningCandidate:
    """A product candidate selected for human annotation."""
    parent_asin: str
    text: str
    brand: str
    category: str
    uncertainty_score: float
    diversity_score: float
    combined_priority: float
    model_predictions: List[Dict[str, Any]]
    embedding: Optional[np.ndarray] = None


class EmbeddingStore:
    """Vector store for 768-dim Amazon product embeddings with Active Learning sampling."""

    def __init__(self, records: Optional[List[ProductRecord]] = None):
        self.records: List[ProductRecord] = []
        self.asins: List[str] = []
        self.matrix: Optional[np.ndarray] = None
        if records:
            self.build_index(records)

    def build_index(self, records: List[ProductRecord]) -> None:
        """Build matrix index from product records with embeddings."""
        valid_records = [r for r in records if r.embedding is not None and len(r.embedding) == 768]
        if not valid_records:
            logger.warning("No records with valid 768d embeddings provided.")
            return

        self.records = valid_records
        self.asins = [r.parent_asin for r in valid_records]
        raw_matrix = np.array([r.embedding for r in valid_records], dtype=np.float32)

        # L2-normalize vectors for fast cosine similarity via dot product
        norms = np.linalg.norm(raw_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = raw_matrix / norms
        logger.info(f"Built embedding index with {len(self.records)} normalized 768d vectors.")

    def find_similar(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
    ) -> List[Tuple[ProductRecord, float]]:
        """Find the top-k most semantically similar products to a given 768d embedding."""
        if self.matrix is None or len(self.records) == 0:
            return []

        query = np.array(query_vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm > 0:
            query = query / norm

        scores = np.dot(self.matrix, query)
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [(self.records[idx], float(scores[idx])) for idx in top_indices]

    def sample_diversity(self, n_samples: int = 50, random_state: int = 42) -> List[ProductRecord]:
        """Select diverse product samples across the 768d feature space using K-Means clustering."""
        if self.matrix is None or len(self.records) == 0:
            return []

        n_samples = min(n_samples, len(self.records))
        if n_samples <= 0:
            return []

        kmeans = MiniBatchKMeans(
            n_clusters=n_samples,
            random_state=random_state,
            batch_size=min(256, len(self.records)),
            n_init="auto",
        )
        cluster_labels = kmeans.fit_predict(self.matrix)
        cluster_centers = kmeans.cluster_centers_

        # Normalize cluster centers
        center_norms = np.linalg.norm(cluster_centers, axis=1, keepdims=True)
        center_norms[center_norms == 0] = 1.0
        normalized_centers = cluster_centers / center_norms

        selected_records: List[ProductRecord] = []
        for cluster_id in range(n_samples):
            # Find the sample closest to the cluster centroid
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            if len(cluster_indices) == 0:
                continue
            sub_matrix = self.matrix[cluster_indices]
            center = normalized_centers[cluster_id]
            sims = np.dot(sub_matrix, center)
            best_idx = cluster_indices[np.argmax(sims)]
            selected_records.append(self.records[best_idx])

        return selected_records

    def calculate_uncertainty(
        self,
        model: EcommerceNERModel,
        record: ProductRecord,
    ) -> Tuple[float, List[Dict[str, Any]]]:
        """Estimate model uncertainty on a product text.

        Uncertainty is higher when:
        - Entity count is low despite a descriptive title
        - Spans have low beam confidence scores or coverage is low
        """
        pred = model.predict_entities(record.title)
        entities = pred.get("entities", [])
        text_words = len(record.title.split())

        if text_words == 0:
            return 0.0, entities

        if len(entities) == 0:
            return 0.95, entities

        # Ratio of tagged words vs total words
        tagged_words = sum(len(e["text"].split()) for e in entities)
        coverage_ratio = min(1.0, tagged_words / max(text_words, 1))

        # Average confidence across extracted entities
        avg_confidence = float(np.mean([float(e.get("score", 1.0)) for e in entities]))

        # Uncertainty combines low coverage and low model prediction confidence
        coverage_uncertainty = max(0.0, 1.0 - coverage_ratio)
        confidence_uncertainty = max(0.0, 1.0 - avg_confidence)
        uncertainty = 0.6 * coverage_uncertainty + 0.4 * confidence_uncertainty
        uncertainty = max(0.05, min(0.95, uncertainty))

        return uncertainty, entities

    def sample_active_learning_pool(
        self,
        model: EcommerceNERModel,
        n_samples: int = 50,
        uncertainty_weight: float = 0.6,
        diversity_weight: float = 0.4,
    ) -> List[ActiveLearningCandidate]:
        """Hybrid active learning sampler: balances high model uncertainty with 768d embedding diversity.

        Returns candidate list formatted ready for human annotator review / web interface.
        """
        if self.matrix is None or len(self.records) == 0:
            return []

        # Precompute normalized global centroid across all normalized embeddings in store
        global_center = np.mean(self.matrix, axis=0)
        norm = np.linalg.norm(global_center)
        if norm > 0:
            global_center = global_center / norm

        # 1. Pre-filter diverse candidate pool (e.g. 3x n_samples)
        candidate_pool = self.sample_diversity(n_samples=min(n_samples * 3, len(self.records)))

        candidates: List[ActiveLearningCandidate] = []
        for i, rec in enumerate(candidate_pool):
            uncertainty, ents = self.calculate_uncertainty(model, rec)

            # Diversity score based on distance from precomputed global centroid
            if rec.embedding is not None and len(rec.embedding) > 0:
                rec_emb = rec.embedding / max(np.linalg.norm(rec.embedding), 1e-6)
                diversity = 1.0 - float(np.dot(rec_emb, global_center))  # Farthest from center = higher diversity
            else:
                diversity = 0.5

            combined_priority = (uncertainty_weight * uncertainty) + (diversity_weight * diversity)

            candidates.append(
                ActiveLearningCandidate(
                    parent_asin=rec.parent_asin,
                    text=rec.title,
                    brand=rec.brand,
                    category=rec.main_category,
                    uncertainty_score=round(uncertainty, 4),
                    diversity_score=round(diversity, 4),
                    combined_priority=round(combined_priority, 4),
                    model_predictions=ents,
                    embedding=rec.embedding,
                )
            )

        # Sort by combined priority descending
        candidates.sort(key=lambda c: c.combined_priority, reverse=True)
        return candidates[:n_samples]
