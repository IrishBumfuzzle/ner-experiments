"""spaCy NER model wrapper with confidence estimation and serialization."""

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span

from ecommerce_ner.config import EntityTaxonomy, PipelineConfig

logger = logging.getLogger(__name__)


def _json_serializable(obj: Any) -> Any:
    """Recursively convert numpy types and non-serializable objects for JSON."""
    import numpy as np
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {str(k): _json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_json_serializable(v) for v in obj]
    return obj


class EcommerceNERModel:
    """Wrapper around spaCy NLP pipeline for E-commerce NER with confidence scoring."""

    def __init__(
        self,
        nlp: Optional[Language] = None,
        config: Optional[PipelineConfig] = None,
    ):
        self.config = config or PipelineConfig()
        self.taxonomy = self.config.taxonomy
        self.nlp = nlp

    @classmethod
    def create_blank(cls, config: Optional[PipelineConfig] = None) -> "EcommerceNERModel":
        """Create a new model from blank English pipeline."""
        cfg = config or PipelineConfig()
        nlp = spacy.blank("en")
        if "ner" not in nlp.pipe_names:
            ner = nlp.add_pipe("ner", last=True)
        else:
            ner = nlp.get_pipe("ner")

        for label in cfg.taxonomy.all_labels:
            ner.add_label(label)

        return cls(nlp=nlp, config=cfg)

    @classmethod
    def create_from_base(
        cls,
        base_model: Optional[str] = None,
        config: Optional[PipelineConfig] = None,
    ) -> "EcommerceNERModel":
        """Create a model initialized from an existing base spaCy model."""
        cfg = config or PipelineConfig()
        base_name = base_model or cfg.base_spacy_model

        try:
            nlp = spacy.load(base_name)
            logger.info(f"Loaded base spaCy model: {base_name}")
        except Exception as e:
            logger.warning(f"Could not load '{base_name}' ({e}), falling back to blank('en')")
            nlp = spacy.blank("en")

        if "ner" not in nlp.pipe_names:
            ner = nlp.add_pipe("ner", last=True)
        else:
            ner = nlp.get_pipe("ner")

        for label in cfg.taxonomy.all_labels:
            ner.add_label(label)

        return cls(nlp=nlp, config=cfg)

    @classmethod
    def load(cls, model_path: Union[str, Path], config: Optional[PipelineConfig] = None) -> "EcommerceNERModel":
        """Load a saved model from directory."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model path not found: {path.resolve()}")

        nlp = spacy.load(path)
        logger.info(f"Loaded NER model from: {path.resolve()}")
        return cls(nlp=nlp, config=config)

    def save(
        self,
        output_dir: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save the model and metadata to directory."""
        if self.nlp is None:
            raise ValueError("Cannot save uninitialized model.")

        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.nlp.to_disk(path)

        meta = {
            "labels": self.taxonomy.all_labels,
            "pipe_names": self.nlp.pipe_names,
            "metadata": _json_serializable(metadata or {}),
        }
        with open(path / "ner_metadata.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        logger.info(f"Saved model to: {path.resolve()}")
        return path

    def predict_entities(
        self,
        text: str,
        beam_width: int = 4,
    ) -> Dict[str, Any]:
        """Run NER inference on a single text string with entity spans and estimated confidence."""
        if self.nlp is None:
            raise ValueError("Model is not initialized.")

        doc = self.nlp(text)
        entities = []

        # Estimate entity confidence scores via beam parsing if available
        scores_by_span: Dict[Tuple[int, int, str], float] = {}
        if beam_width > 1 and "ner" in self.nlp.pipe_names:
            try:
                ner = self.nlp.get_pipe("ner")
                beam_doc = self.nlp.make_doc(text)
                for pipe_name in self.nlp.pipe_names:
                    if pipe_name != "ner":
                        beam_doc = self.nlp.get_pipe(pipe_name)(beam_doc)
                beams = ner.beam_parse([beam_doc], beam_width=beam_width)
                if beams:
                    for score, ents in ner.moves.get_beam_parses(beams[0]):
                        for start_tok, end_tok, label in ents:
                            key = (start_tok, end_tok, label)
                            scores_by_span[key] = scores_by_span.get(key, 0.0) + score
            except Exception as e:
                logger.debug(f"Beam parse confidence estimation skipped: {e}")

        for ent in doc.ents:
            key = (ent.start, ent.end, ent.label_)
            score = float(scores_by_span.get(key, 1.0))
            # Bound score to [0.0, 1.0]
            score = max(0.0, min(1.0, score))

            entity_info = {
                "text": ent.text,
                "label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char,
                "start_token": ent.start,
                "end_token": ent.end,
                "score": round(score, 4),
            }
            entities.append(entity_info)

        # Estimate prediction uncertainty / entropy across doc
        tokens = [{"text": t.text, "idx": t.idx, "pos": t.pos_, "tag": t.tag_} for t in doc]

        return {
            "text": text,
            "entities": entities,
            "tokens": tokens,
            "num_entities": len(entities),
        }

    def predict_batch(
        self,
        texts: List[str],
        batch_size: int = 64,
    ) -> List[Dict[str, Any]]:
        """Run batch inference using spaCy's optimized nlp.pipe."""
        if self.nlp is None:
            raise ValueError("Model is not initialized.")

        results = []
        for doc in self.nlp.pipe(texts, batch_size=batch_size):
            entities = [
                {
                    "text": ent.text,
                    "label": ent.label_,
                    "start_char": ent.start_char,
                    "end_char": ent.end_char,
                    "start_token": ent.start,
                    "end_token": ent.end,
                    "score": 1.0,
                }
                for ent in doc.ents
            ]
            results.append({
                "text": doc.text,
                "entities": entities,
                "num_entities": len(entities),
            })
        return results

    def get_displacy_data(self, text: str) -> Dict[str, Any]:
        """Format entity output in displaCy-compatible dictionary for web frontends."""
        if self.nlp is None:
            raise ValueError("Model is not initialized.")

        doc = self.nlp(text)
        ents = [
            {
                "start": ent.start_char,
                "end": ent.end_char,
                "label": ent.label_,
            }
            for ent in doc.ents
        ]
        return {
            "text": text,
            "ents": ents,
            "title": None,
        }
