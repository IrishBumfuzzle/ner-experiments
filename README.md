# E-Commerce spaCy NER Pipeline

A high-performance, modular, and **retrainable** Named Entity Recognition (NER) pipeline built with **spaCy** for Amazon product titles, features, and metadata. Integrated with 768-dimensional dense product embeddings for semantic search and active learning.

---

## Key Capabilities

1. **E-Commerce Entity Taxonomy**:
   - `BRAND`: Brand names (*Apple*, *Samsung*, *OtterBox*, *Spigen*, *MMOBIEL*, *Bastmei*, etc.)
   - `PRODUCT_TYPE`: Product category (*Screen Protector*, *Flex Cable*, *Wallet Case*, *Wireless Charger*, *Stand*, etc.)
   - `COMPATIBLE_DEVICE`: Target device/model (*iPhone 14 Pro Max*, *Galaxy S22*, *OnePlus 7T*, *iPad Pro*, etc.)
   - `MATERIAL`: Construction materials (*Tempered Glass*, *Liquid Silicone*, *Hard PC*, *Leather*, etc.)
   - `COLOR_ATTR`: Finish and key attributes (*Clear*, *Matte Black*, *Rose Gold*, *Ultra Thin*, *Shockproof*, etc.)

2. **Incremental Retrainability (Anti-Catastrophic Forgetting)**:
   - Fine-tunes existing checkpoints with new human feedback and active learning corrections.
   - **Exemplar Replay Buffer**: Mixes historical samples with new annotations to prevent catastrophic forgetting.
   - Automatic versioning: saves versioned checkpoints (`models/ner_v_<timestamp>`) and updates `models/ner_latest`.

3. **768-Dimensional Embedding Integration**:
   - Parses and indexes dense embeddings from `products.csv`.
   - **Active Learning Sampler**: Combines model uncertainty with 768d feature space diversity (K-Means centroid distance) to query high-value candidates for human review.

4. **Future Web Interface Ready**:
   - High-level prediction API with displaCy HTML & JSON schema outputs compatible with Label Studio / Prodigy / React annotator web interfaces.

---

## Directory Structure

```
├── ecommerce_ner/
│   ├── __init__.py           # Package exports
│   ├── config.py             # Config dataclasses & taxonomy
│   ├── data_loader.py        # Streaming parser for products.csv & 768d embeddings
│   ├── bootstrapper.py       # Silver annotation generator & span resolver
│   ├── model.py              # spaCy NER wrapper with confidence scoring
│   ├── trainer.py            # Training & incremental retraining engine with replay buffer
│   ├── embeddings.py         # 768d embedding store & active learning sampler
│   ├── inference.py          # Production prediction API & web annotator schemas
│   └── cli.py                # Rich CLI interface (bootstrap, train, retrain, eval, predict)
├── examples/
│   └── demo_pipeline.py      # End-to-end demonstration script
├── tests/
│   └── test_pipeline.py      # Unit & integration pytest test suite
├── products.csv              # Amazon products dataset (88k items + 768d embeddings)
├── pyproject.toml            # Package configuration
└── README.md                 # Documentation
```

---

## Quickstart

### 1. Setup Environment
```bash
# Using uv or virtualenv
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### 2. Run End-to-End Demo
```bash
python examples/demo_pipeline.py
```

### 3. Run Automated Tests
```bash
pytest -v tests/
```

---

## CLI Usage

### Bootstrap Silver Dataset from `products.csv`
```bash
ecommerce-ner bootstrap --csv products.csv --limit 3000 --output data_processed
```

### Train Baseline NER Model
```bash
ecommerce-ner train --epochs 10 --base-model en_core_web_sm --output models/ner_latest
```

### Evaluate on Test Dataset
```bash
ecommerce-ner evaluate --model models/ner_latest --test data_processed/test.spacy
```

### Predict on Custom Text
```bash
ecommerce-ner predict --text "Spigen Tough Armor Designed for iPhone 14 Pro Max Case (2022) - Black"
```

### Active Learning: Sample Candidates for Human Annotation
```bash
ecommerce-ner sample-active --csv products.csv --pool-size 500 --n-samples 20 --output data_processed/active_learning_queue.json
```

### Retrain Model with Human Corrections
```bash
ecommerce-ner retrain --feedback data_processed/sample_human_feedback.json --replay-ratio 0.25 --epochs 6
```

---

## Python API Example

```python
from ecommerce_ner import EcommercePredictor, EcommerceNERTrainer, EmbeddingStore, AmazonProductsLoader

# 1. Inference
predictor = EcommercePredictor("models/ner_latest")
entities = predictor.extract_entities("MMOBIEL Earspeaker Light Sensor Flex Cable Compatible with iPhone Xs Max")
print(entities)

# 2. Incremental Retraining with New Annotations
trainer = EcommerceNERTrainer()
model, result = trainer.retrain(
    new_annotations=[
        {
            "text": "Anker 737 Power Bank 24000mAh Portable Charger",
            "entities": [[0, 5, "BRAND"], [10, 20, "PRODUCT_TYPE"], [31, 47, "PRODUCT_TYPE"]],
        }
    ],
    base_model_path="models/ner_latest",
    replay_ratio=0.25,
    n_epochs=5,
)
print(f"Retrained to version: {result['version']}, Val F1: {result['best_f1']}")
```

---

## Launch Human-in-the-Loop Web Studio

```bash
# Launch interactive web studio
ecommerce-ner studio --port 8000
```
Open **`http://127.0.0.1:8000`** for interactive drag-to-highlight tagging, hotkeys, active learning queue management, and 1-click model retraining.

---

## Adding & Extending Models

For detailed architecture guides, code templates, and walkthroughs on integrating custom models:
- **[Model Extension & Integration Guide](docs/MODEL_EXTENSION_GUIDE.md)**
  - Upgrading to transformer backbones (`en_core_web_trf`, `DeBERTa`, `RoBERTa`)
  - Adding custom entity categories and taxonomies
  - Adding multi-task heads (`textcat` product categorization)
  - Upgrading / regenerating product dense embeddings (`sentence-transformers`, `BGE`)
  - Entity linking & canonical catalog normalization

