"""Configuration settings and constants for the E-commerce spaCy NER pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class EntityTaxonomy:
    """Standard entity types for e-commerce NER."""
    BRAND: str = "BRAND"
    PRODUCT_TYPE: str = "PRODUCT_TYPE"
    COMPATIBLE_DEVICE: str = "COMPATIBLE_DEVICE"
    MATERIAL: str = "MATERIAL"
    COLOR_ATTR: str = "COLOR_ATTR"

    @property
    def all_labels(self) -> List[str]:
        return [
            self.BRAND,
            self.PRODUCT_TYPE,
            self.COMPATIBLE_DEVICE,
            self.MATERIAL,
            self.COLOR_ATTR,
        ]


@dataclass
class PipelineConfig:
    """Global configuration for the NER pipeline."""
    # Data paths
    data_csv_path: Path = Path("products.csv")
    output_dir: Path = Path("data_processed")
    models_dir: Path = Path("models")
    latest_model_dir: Path = Path("models/ner_latest")

    # Base spaCy model
    base_spacy_model: str = "en_core_web_sm"

    # Training settings
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    random_seed: int = 42

    # Hyperparameters for training
    batch_size: int = 32
    dropout: float = 0.2
    learn_rate: float = 0.001
    n_epochs: int = 15
    patience: int = 4

    # Incremental retraining & anti-forgetting replay buffer
    replay_ratio: float = 0.25  # Proportion of historical samples to mix with new human feedback
    retrain_epochs: int = 8
    retrain_learn_rate: float = 0.0005
    retrain_dropout: float = 0.15

    # Embedding settings
    embedding_dim: int = 768

    # Taxonomy
    taxonomy: EntityTaxonomy = field(default_factory=EntityTaxonomy)

    def ensure_directories(self) -> None:
        """Create necessary directories if they do not exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.latest_model_dir.parent.mkdir(parents=True, exist_ok=True)
