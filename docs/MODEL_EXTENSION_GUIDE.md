# Model Extension & Integration Guide

This guide provides comprehensive, step-by-step instructions for extending, upgrading, and adding new machine learning models to the **E-Commerce NLP & NER Pipeline**.

---

## Table of Contents

1. [Architecture & Model Contract](#1-architecture--model-contract)
2. [Scenario 1: Upgrading Base spaCy Pipelines (`trf`, `lg`, `md`)](#2-scenario-1-upgrading-base-spacy-pipelines)
3. [Scenario 2: Extending Entity Labels & Taxonomies](#3-scenario-2-extending-entity-labels--taxonomies)
4. [Scenario 3: Integrating Hugging Face Transformers (`DeBERTa`, `RoBERTa`)](#4-scenario-3-integrating-hugging-face-transformers)
5. [Scenario 4: Adding Multi-Task Heads (Category Classification / `textcat`)](#5-scenario-4-adding-multi-task-heads)
6. [Scenario 5: Swapping / Upgrading Embedding Models (384d, 768d, 1536d)](#6-scenario-5-swapping--upgrading-embedding-models)
7. [Scenario 6: Adding Entity Linking & Catalog Normalization](#7-scenario-6-adding-entity-linking--catalog-normalization)
8. [Connecting New Models to the Web Annotation Studio](#8-connecting-new-models-to-the-web-annotation-studio)
9. [Testing & Verification Checklist](#9-testing--verification-checklist)

---

## 1. Architecture & Model Contract

All NER models in this codebase conform to a standardized interface to ensure seamless interoperability with the **DataLoader**, **Retraining Engine**, **Active Learning Sampler**, and the **Web Annotation Studio**.

### Standard Model Interface Contract

```python
from typing import Any, Dict, List, Optional
from pathlib import Path

class BaseNERModel:
    """Standard contract for all NER models in the pipeline."""

    def predict_entities(
        self,
        text: str,
        beam_width: int = 4
    ) -> Dict[str, Any]:
        """
        Extract named entities with character spans and confidence scores.
        
        Returns:
            {
                "text": str,
                "entities": [
                    {
                        "text": str,          # Entity substring (e.g. "Spigen")
                        "label": str,         # Entity label (e.g. "BRAND")
                        "start_char": int,    # Character start offset (inclusive)
                        "end_char": int,      # Character end offset (exclusive)
                        "start_token": int,   # Token start index
                        "end_token": int,     # Token end index
                        "score": float,       # Confidence score in [0.0, 1.0]
                    }, ...
                ],
                "tokens": [{"text": str, "idx": int, "pos": str}, ...],
                "num_entities": int
            }
        """
        raise NotImplementedError

    def predict_batch(
        self,
        texts: List[str],
        batch_size: int = 64
    ) -> List[Dict[str, Any]]:
        """Batch inference for high throughput."""
        raise NotImplementedError

    def get_displacy_data(self, text: str) -> Dict[str, Any]:
        """Format for displaCy / HTML span rendering."""
        raise NotImplementedError

    def save(self, output_dir: Path, metadata: Optional[Dict[str, Any]] = None) -> Path:
        """Serialize model weights and metadata to directory."""
        raise NotImplementedError

    @classmethod
    def load(cls, model_path: Path) -> "BaseNERModel":
        """Deserialize model from directory."""
        raise NotImplementedError
```

---

## 2. Scenario 1: Upgrading Base spaCy Pipelines

The pipeline supports any spaCy English pipeline as the base model backbone:

| Model Name | Size | Speed | Accuracy | Backbone Type |
|---|---|---|---|---|
| `en_core_web_sm` (Default) | 12 MB | ~40,000 wps | Good | Small CNN / Tok2Vec |
| `en_core_web_md` | 40 MB | ~30,000 wps | High | Medium CNN + 300d GloVe Vectors |
| `en_core_web_lg` | 560 MB | ~25,000 wps | Very High | Large CNN + 300d GloVe Vectors (500k keys) |
| `en_core_web_trf` | 440 MB | ~3,000 wps (GPU recommended) | State-of-the-Art | RoBERTa-base Transformer |

### How to Switch:

1. **Download the desired spaCy model**:
   ```bash
   # Medium model
   python -m spacy download en_core_web_md

   # Large model
   python -m spacy download en_core_web_lg

   # Transformer model
   python -m spacy download en_core_web_trf
   ```

2. **Train using the new base model**:
   ```bash
   # CLI
   ecommerce-ner train --base-model en_core_web_md --epochs 10 --output models/ner_latest
   ```

3. **Or in Python**:
   ```python
   from ecommerce_ner import PipelineConfig, EcommerceNERTrainer, EcommerceNERModel

   config = PipelineConfig(base_spacy_model="en_core_web_lg")
   model = EcommerceNERModel.create_from_base("en_core_web_lg", config=config)

   trainer = EcommerceNERTrainer(config=config)
   trained_model, metrics = trainer.train(
       train_data="data_processed/train.spacy",
       val_data="data_processed/dev.spacy",
       model=model,
       n_epochs=10
   )
   ```

---

## 3. Scenario 2: Extending Entity Labels & Taxonomies

To add new entity categories (e.g., `PRICE`, `WARRANTY`, `QUANTITY_PACK`, `COMPATIBLE_PORT`):

### Step 1: Update `EntityTaxonomy` in `ecommerce_ner/config.py`

```python
@dataclass
class EntityTaxonomy:
    """Standard entity types for e-commerce NER."""
    BRAND: str = "BRAND"
    PRODUCT_TYPE: str = "PRODUCT_TYPE"
    COMPATIBLE_DEVICE: str = "COMPATIBLE_DEVICE"
    MATERIAL: str = "MATERIAL"
    COLOR_ATTR: str = "COLOR_ATTR"
    
    # --- New Custom Entities ---
    QUANTITY_PACK: str = "QUANTITY_PACK"      # e.g., "2 Pack", "3-Pack"
    WARRANTY: str = "WARRANTY"                # e.g., "Lifetime Warranty"
    PORT_TYPE: str = "PORT_TYPE"              # e.g., "USB-C", "Lightning"

    @property
    def all_labels(self) -> List[str]:
        return [
            self.BRAND,
            self.PRODUCT_TYPE,
            self.COMPATIBLE_DEVICE,
            self.MATERIAL,
            self.COLOR_ATTR,
            self.QUANTITY_PACK,
            self.WARRANTY,
            self.PORT_TYPE,
        ]
```

### Step 2: Add Regex/Rule Patterns to `SilverAnnotationBootstrapper`

In `ecommerce_ner/bootstrapper.py`:
```python
# In _compile_patterns():
pack_pattern = r"\b(?:\d+\s*(?:Pack|pk|pcs|Pieces|Set))\b"
self.pack_regex = re.compile(pack_pattern, re.IGNORECASE)

# In extract_spans():
for match in self.pack_regex.finditer(text):
    raw_spans.append((match.start(), match.end(), self.taxonomy.QUANTITY_PACK, 7))
```

### Step 3: Re-bootstrap and Train

```bash
ecommerce-ner bootstrap --limit 5000
ecommerce-ner train --epochs 10
```

---

## 4. Scenario 3: Integrating Hugging Face Transformers

To integrate a PyTorch/Hugging Face `AutoModelForTokenClassification` (e.g. `microsoft/deberta-v3-base` or `roberta-base`):

### Adapter Code Template (`ecommerce_ner/models/hf_adapter.py`)

```python
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from typing import Any, Dict, List, Optional
from pathlib import Path

class HuggingFaceNERAdapter:
    """Adapter wrapping Hugging Face Token Classification for E-Commerce pipeline."""

    def __init__(self, model_name_or_path: str, labels: List[str], device: str = "cpu"):
        self.device = 0 if device == "cuda" and torch.cuda.is_available() else -1
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name_or_path)
        self.labels = labels
        self.pipeline = pipeline(
            "ner",
            model=self.model,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple",
            device=self.device,
        )

    def predict_entities(self, text: str, beam_width: int = 4) -> Dict[str, Any]:
        raw_results = self.pipeline(text)
        entities = []
        for r in raw_results:
            entities.append({
                "text": r["word"],
                "label": r["entity_group"],
                "start_char": r["start"],
                "end_char": r["end"],
                "start_token": 0,
                "end_token": 0,
                "score": round(float(r["score"]), 4),
            })

        tokens = [{"text": w, "idx": text.find(w), "pos": ""} for w in text.split()]
        return {
            "text": text,
            "entities": entities,
            "tokens": tokens,
            "num_entities": len(entities),
        }

    def get_displacy_data(self, text: str) -> Dict[str, Any]:
        res = self.predict_entities(text)
        ents = [{"start": e["start_char"], "end": e["end_char"], "label": e["label"]} for e in res["entities"]]
        return {"text": text, "ents": ents, "title": None}

    def save(self, output_dir: Path, metadata: Optional[Dict[str, Any]] = None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        return output_dir
```

---

## 5. Scenario 4: Adding Multi-Task Heads (Category Classification / `textcat`)

You can train a joint **NER + Category Classifier** inside the same spaCy pipeline:

```python
import spacy
from spacy.pipeline.textcat_multilabel import TextCategorizer

def add_category_classifier_to_pipeline(nlp: spacy.language.Language, categories: List[str]):
    """Add textcat component alongside NER in the spaCy pipeline."""
    if "textcat" not in nlp.pipe_names:
        textcat = nlp.add_pipe("textcat", last=True)
    else:
        textcat = nlp.get_pipe("textcat")

    for cat in categories:
        textcat.add_label(cat)

    return nlp

# Inference on Joint Pipeline:
def predict_product_joint(nlp, text: str):
    doc = nlp(text)
    entities = [{"text": e.text, "label": e.label_} for e in doc.ents]
    top_category = max(doc.cats.items(), key=lambda x: x[1])
    return {
        "text": text,
        "entities": entities,
        "predicted_category": top_category[0],
        "category_confidence": round(float(top_category[1]), 4),
    }
```

---

## 6. Scenario 5: Swapping / Upgrading Embedding Models

The dataset comes with 768-dimensional dense vectors in `products.csv`. If you wish to regenerate or upgrade embeddings using `sentence-transformers`:

### Embedding Regeneration Utility (`ecommerce_ner/models/embedder.py`)

```python
import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer

class ProductEmbedder:
    """Utility for generating dense vector embeddings for products."""

    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2"):
        # Other great choices: 'BAAI/bge-base-en-v1.5' (768d), 'all-MiniLM-L6-v2' (384d)
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """Generate L2-normalized embeddings for a list of texts."""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return embeddings.astype(np.float32)
```

### Updating `EmbeddingStore` Dimension in `ecommerce_ner/config.py`:
```python
# In PipelineConfig:
embedding_dim: int = 384  # e.g., for MiniLM, or 768 for all-mpnet / bge-base
```

---

## 7. Scenario 6: Adding Entity Linking & Catalog Normalization

To map noisy entity spans (e.g. `"iPhone 14 Pro Max"`, `"Apple Watch 44mm"`) to canonical product SKUs:

```python
class CanonicalEntityLinker:
    """Resolves string spans to canonical knowledge base entities."""

    def __init__(self):
        self.brand_aliases = {
            "apple inc": "BRAND_APPLE",
            "apple": "BRAND_APPLE",
            "samsung electronics": "BRAND_SAMSUNG",
            "samsung": "BRAND_SAMSUNG",
            "spigen inc": "BRAND_SPIGEN",
            "spigen": "BRAND_SPIGEN",
        }

    def resolve_brand(self, span_text: str) -> Optional[str]:
        cleaned = span_text.strip().lower()
        return self.brand_aliases.get(cleaned, f"BRAND_GENERIC_{cleaned.upper()}")
```

---

## 8. Connecting New Models to the Web Annotation Studio

The Web Studio in `ecommerce_ner/web/app.py` dynamically loads the active model from `models/ner_latest`:

1. When your custom model is saved to `models/ner_latest`, it is automatically detected and loaded on server startup or reload.
2. To dynamically switch models in `app.py`:
   ```python
   # In ecommerce_ner/web/app.py:
   state.model = MyCustomNERModel.load("models/my_custom_model")
   state.reload_model()
   ```
3. Endpoints like `/api/sample/next`, `/api/predict`, and `/api/retrain` automatically utilize the updated model class.

---

## 9. Testing & Verification Checklist

When adding any new model or extension, run the verification checklist:

1. **Unit Test Spans & Confidence**:
   - Verify `predict_entities()` returns valid entity boundaries (`start_char < end_char`).
   - Verify `score` is a float in `[0.0, 1.0]`.
2. **Serialization**:
   - Verify `model.save(dir)` and `ModelClass.load(dir)` can reload weights without loss.
3. **Pipeline Compatibility**:
   - Verify `tests/test_pipeline.py` and `tests/test_web.py` pass cleanly:
     ```bash
     pytest -v tests/
     ```
4. **Benchmarking**:
   - Evaluate against `data_processed/test.spacy`:
     ```bash
     ecommerce-ner evaluate --model models/my_new_model --test data_processed/test.spacy
     ```
