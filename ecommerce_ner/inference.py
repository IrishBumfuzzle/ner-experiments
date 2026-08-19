"""High-level inference API for predicting e-commerce entities and formatting for web interfaces."""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import ProductRecord
from ecommerce_ner.model import EcommerceNERModel

logger = logging.getLogger(__name__)


class EcommercePredictor:
    """Production-ready inference wrapper for E-commerce NER."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        config: Optional[PipelineConfig] = None,
    ):
        self.config = config or PipelineConfig()
        m_path = model_path or self.config.latest_model_dir
        self.model = EcommerceNERModel.load(m_path, config=self.config)

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract named entities from raw text string."""
        res = self.model.predict_entities(text)
        return res["entities"]

    def predict_product(self, record: ProductRecord) -> Dict[str, Any]:
        """Run prediction on a product record and include metadata."""
        entities = self.extract_entities(record.title)
        return {
            "parent_asin": record.parent_asin,
            "title": record.title,
            "brand_metadata": record.brand,
            "category_metadata": record.main_category,
            "entities": entities,
            "entity_counts": {
                label: sum(1 for e in entities if e["label"] == label)
                for label in self.config.taxonomy.all_labels
            },
        }

    def predict_batch(self, texts: List[str], batch_size: int = 64) -> List[Dict[str, Any]]:
        """Run batch inference over a list of texts."""
        return self.model.predict_batch(texts, batch_size=batch_size)

    def format_for_web_annotator(
        self,
        text: str,
        asin: Optional[str] = None,
        brand: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Format prediction for web human-in-the-loop annotation interface.

        Compatible with standard annotation tool schemas (e.g., Label Studio / Prodigy / React Web UI).
        """
        res = self.model.predict_entities(text)
        spans = []
        for ent in res["entities"]:
            spans.append({
                "start": ent["start_char"],
                "end": ent["end_char"],
                "label": ent["label"],
                "text": ent["text"],
                "score": ent.get("score", 1.0),
            })

        return {
            "id": asin or "",
            "text": text,
            "brand_hint": brand or "",
            "spans": spans,
            "available_labels": self.config.taxonomy.all_labels,
        }
