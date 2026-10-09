"""E-commerce Retrainable spaCy NER Pipeline."""

from ecommerce_ner.active_learning import (
    ActiveLearningOrchestrator,
    CycleResult,
    annotations_to_docbin,
    filter_trainable,
)
from ecommerce_ner.al_strategies import (
    AL_STRATEGIES,
    BadgeSampler,
    CommitteeSampler,
    CoreSetSampler,
    MarginSampler,
    NeymanSampler,
    OnlineLTRSampler,
    RandomSampler,
    UncertaintyClusterSampler,
    UncertaintySampler,
    count_corrections,
    sample_candidates,
)
from ecommerce_ner.bootstrapper import SilverAnnotationBootstrapper
from ecommerce_ner.calibration import ConfidenceCalibrator, calibrate_model
from ecommerce_ner.config import EntityTaxonomy, PipelineConfig
from ecommerce_ner.curation import curate_training_set
from ecommerce_ner.data_loader import AmazonProductsLoader, ProductRecord
from ecommerce_ner.embeddings import EmbeddingStore
from ecommerce_ner.evaluation import evaluate_detailed, load_gold_split
from ecommerce_ner.inference import EcommercePredictor
from ecommerce_ner.judge import LLMJudge, judge_error_detection_metrics
from ecommerce_ner.kg import KnowledgeGraph
from ecommerce_ner.llm_client import MockLLMClient, OpenAICompatibleClient
from ecommerce_ner.model import EcommerceNERModel
from ecommerce_ner.scheduler import CycleScheduler, StoppingCriteria
from ecommerce_ner.simulation import GoldData, GoldOracle, SimulationConfig, run_simulation
from ecommerce_ner.synthetic import SyntheticGenerator
from ecommerce_ner.trainer import EcommerceNERTrainer
from ecommerce_ner.triage import TriagePipeline, select_review_batch
from ecommerce_ner.uncertainty import DoubtFeatures, score_texts

__version__ = "0.2.0"
__all__ = [
    "AL_STRATEGIES",
    "ActiveLearningOrchestrator",
    "AmazonProductsLoader",
    "annotations_to_docbin",
    "BadgeSampler",
    "calibrate_model",
    "CommitteeSampler",
    "ConfidenceCalibrator",
    "CoreSetSampler",
    "count_corrections",
    "curate_training_set",
    "CycleResult",
    "CycleScheduler",
    "DoubtFeatures",
    "EntityTaxonomy",
    "EcommerceNERModel",
    "EcommerceNERTrainer",
    "EcommercePredictor",
    "EmbeddingStore",
    "evaluate_detailed",
    "filter_trainable",
    "GoldData",
    "GoldOracle",
    "judge_error_detection_metrics",
    "KnowledgeGraph",
    "LLMJudge",
    "load_gold_split",
    "MarginSampler",
    "MockLLMClient",
    "NeymanSampler",
    "OnlineLTRSampler",
    "OpenAICompatibleClient",
    "PipelineConfig",
    "ProductRecord",
    "RandomSampler",
    "run_simulation",
    "sample_candidates",
    "score_texts",
    "select_review_batch",
    "SilverAnnotationBootstrapper",
    "SimulationConfig",
    "StoppingCriteria",
    "SyntheticGenerator",
    "TriagePipeline",
    "UncertaintyClusterSampler",
    "UncertaintySampler",
]
