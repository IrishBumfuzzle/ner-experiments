"""E-commerce Retrainable spaCy NER Pipeline."""

from ecommerce_ner.active_learning import (
    ActiveLearningOrchestrator,
    CycleResult,
    annotations_to_docbin,
)
from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.config import EntityTaxonomy, PipelineConfig
from ecommerce_ner.data_loader import AmazonProductsLoader, ProductRecord
from ecommerce_ner.embeddings import EmbeddingStore
from ecommerce_ner.inference import EcommercePredictor
from ecommerce_ner.model import EcommerceNERModel
from ecommerce_ner.trainer import EcommerceNERTrainer

__version__ = "0.1.0"
__all__ = [
    "ActiveLearningOrchestrator",
    "AmazonProductsLoader",
    "annotations_to_docbin",
    "CycleResult",
    "EntityTaxonomy",
    "EcommerceNERModel",
    "EcommerceNERTrainer",
    "EcommercePredictor",
    "EmbeddingStore",
    "PipelineConfig",
    "ProductRecord",
    "SilverAnnotationBootstrapper",
]
