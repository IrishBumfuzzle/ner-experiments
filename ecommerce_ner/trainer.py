"""Training and incremental retraining engine for spaCy NER with anti-forgetting replay."""

import datetime
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import spacy
from spacy.scorer import Scorer
from spacy.tokens import Doc, DocBin
from spacy.training import Example
from spacy.util import compounding, minibatch

from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.model import EcommerceNERModel

logger = logging.getLogger(__name__)


def format_example(nlp: spacy.language.Language, text: str, entities: List[Tuple[int, int, str]]) -> Optional[Example]:
    """Create a spaCy training Example from raw text and entity spans with token-boundary snapping."""
    doc = nlp.make_doc(text)
    spans = []
    for start, end, label in entities:
        span = doc.char_span(start, end, label=label, alignment_mode="contract")
        if span is None:
            span = doc.char_span(start, end, label=label, alignment_mode="expand")
        if span is not None:
            spans.append(span)

    doc.ents = spacy.util.filter_spans(spans)
    pred_doc = nlp.make_doc(text)
    return Example(pred_doc, doc)


class EcommerceNERTrainer:
    """Handles initial model training and incremental active-learning retraining."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.config.ensure_directories()

    def _prepare_examples(
        self,
        nlp: spacy.language.Language,
        data: Union[DocBin, List[Dict[str, Any]], Path, str],
    ) -> List[Example]:
        """Convert various data formats (DocBin, JSON, List[Dict]) into spaCy Example list."""
        examples: List[Example] = []

        if isinstance(data, (str, Path)):
            path = Path(data)
            if path.suffix == ".spacy":
                doc_bin = DocBin().from_disk(path)
                docs = list(doc_bin.get_docs(nlp.vocab))
                for doc in docs:
                    pred_doc = nlp.make_doc(doc.text)
                    examples.append(Example(pred_doc, doc))
                return examples
            elif path.suffix == ".json":
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)

        if isinstance(data, DocBin):
            docs = list(data.get_docs(nlp.vocab))
            for doc in docs:
                pred_doc = nlp.make_doc(doc.text)
                examples.append(Example(pred_doc, doc))
            return examples

        if isinstance(data, list):
            for item in data:
                text = item.get("text", "")
                entities = item.get("entities", [])
                clean_entities: List[Tuple[int, int, str]] = []
                for ent in entities:
                    if isinstance(ent, (list, tuple)) and len(ent) == 3:
                        clean_entities.append((int(ent[0]), int(ent[1]), str(ent[2])))
                    elif isinstance(ent, dict):
                        clean_entities.append((int(ent["start"]), int(ent["end"]), str(ent["label"])))
                ex = format_example(nlp, text, clean_entities)
                if ex:
                    examples.append(ex)

        return examples

    def evaluate(
        self,
        model: EcommerceNERModel,
        eval_data: Union[DocBin, List[Dict[str, Any]], Path, str],
    ) -> Dict[str, Any]:
        """Evaluate model on a dataset using spaCy's standard Scorer."""
        if model.nlp is None:
            raise ValueError("Model is uninitialized.")

        examples = self._prepare_examples(model.nlp, eval_data)
        if not examples:
            return {"ents_f": 0.0, "ents_p": 0.0, "ents_r": 0.0, "ents_per_type": {}}

        scores = model.nlp.evaluate(examples)

        ents_per_type = {}
        for label, s in scores.get("ents_per_type", {}).items():
            ents_per_type[label] = {
                "p": round(float(s.get("p", 0.0)), 4),
                "r": round(float(s.get("r", 0.0)), 4),
                "f": round(float(s.get("f", 0.0)), 4),
            }

        return {
            "ents_f": round(float(scores.get("ents_f", 0.0)), 4),
            "ents_p": round(float(scores.get("ents_p", 0.0)), 4),
            "ents_r": round(float(scores.get("ents_r", 0.0)), 4),
            "ents_per_type": ents_per_type,
            "n_samples": len(examples),
        }

    def train(
        self,
        train_data: Union[DocBin, List[Dict[str, Any]], Path, str],
        val_data: Optional[Union[DocBin, List[Dict[str, Any]], Path, str]] = None,
        model: Optional[EcommerceNERModel] = None,
        n_epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        dropout: Optional[float] = None,
        learn_rate: Optional[float] = None,
        output_dir: Optional[Union[str, Path]] = None,
        seed: Optional[int] = None,
    ) -> Tuple[EcommerceNERModel, Dict[str, Any]]:
        """Train a baseline spaCy NER model from scratch or base model.

        ``seed`` (default ``config.random_seed``) seeds python / numpy / thinc via
        ``spacy.util.fix_random_seed`` so dropout -- and hence the trained model --
        is reproducible.
        """
        cfg = self.config
        spacy.util.fix_random_seed(cfg.random_seed if seed is None else seed)
        n_epochs = n_epochs or cfg.n_epochs
        dropout = dropout or cfg.dropout
        learn_rate = learn_rate or cfg.learn_rate
        batch_size = batch_size or cfg.batch_size
        patience = cfg.patience
        out_dir = Path(output_dir or cfg.latest_model_dir)

        if model is None:
            model = EcommerceNERModel.create_from_base(cfg.base_spacy_model, config=cfg)

        nlp = model.nlp
        train_examples = self._prepare_examples(nlp, train_data)

        if not train_examples:
            raise ValueError("No valid training examples available.")

        logger.info(f"Starting training on {len(train_examples)} examples for {n_epochs} epochs.")

        try:
            optimizer = nlp.resume_training()
        except Exception:
            optimizer = nlp.initialize(lambda: train_examples)

        if hasattr(optimizer, "learn_rate"):
            optimizer.learn_rate = learn_rate

        best_f1 = -1.0
        epochs_without_improvement = 0
        history: List[Dict[str, Any]] = []

        for epoch in range(1, n_epochs + 1):
            random.seed(cfg.random_seed + epoch)
            random.shuffle(train_examples)
            losses: Dict[str, float] = {}

            # Compounding batch size using configured batch size
            batches = minibatch(train_examples, size=compounding(4.0, float(batch_size), 1.001))
            with nlp.select_pipes(enable=["ner"]):
                for batch in batches:
                    nlp.update(batch, drop=dropout, sgd=optimizer, losses=losses)

            ner_loss = losses.get("ner", 0.0)

            # Validation
            val_metrics = {}
            if val_data is not None:
                val_metrics = self.evaluate(model, val_data)
                val_f1 = val_metrics["ents_f"]
            else:
                val_f1 = 1.0 / (1.0 + ner_loss)

            epoch_summary = {
                "epoch": epoch,
                "loss": round(ner_loss, 4),
                "val_f1": val_f1,
                "val_metrics": val_metrics,
            }
            history.append(epoch_summary)
            logger.info(f"Epoch {epoch}/{n_epochs} - Loss: {ner_loss:.4f} | Val F1: {val_f1:.4f}")

            if val_f1 > best_f1:
                best_f1 = val_f1
                epochs_without_improvement = 0
                # Save model outside select_pipes so all pipes remain enabled in saved config
                model.save(
                    out_dir,
                    metadata={
                        "epoch": epoch,
                        "val_f1": best_f1,
                        "train_samples": len(train_examples),
                        "history": history,
                        "created_at": datetime.datetime.now().isoformat(),
                    },
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    logger.info(
                        f"Early stopping triggered at epoch {epoch} after {patience} epochs without improvement."
                    )
                    break

        # Reload best saved model from disk to ensure returned model is at peak validation performance
        if out_dir.exists():
            model = EcommerceNERModel.load(out_dir, config=cfg)

        training_result = {
            "best_f1": best_f1,
            "final_loss": history[-1]["loss"] if history else 0.0,
            "history": history,
            "saved_to": str(out_dir.resolve()),
        }
        return model, training_result

    def retrain(
        self,
        new_annotations: Union[List[Dict[str, Any]], Path, str],
        base_model_path: Optional[Union[str, Path]] = None,
        historical_data: Optional[Union[DocBin, List[Dict[str, Any]], Path, str]] = None,
        val_data: Optional[Union[DocBin, List[Dict[str, Any]], Path, str]] = None,
        replay_ratio: Optional[float] = None,
        n_epochs: Optional[int] = None,
        learn_rate: Optional[float] = None,
        dropout: Optional[float] = None,
        output_dir: Optional[Union[str, Path]] = None,
        seed: Optional[int] = None,
    ) -> Tuple[EcommerceNERModel, Dict[str, Any]]:
        """Incrementally retrain existing model on new human/active learning annotations.

        Uses Exemplar Replay Buffer to mix previous annotations and avoid catastrophic forgetting.
        ``seed`` (default ``config.random_seed``) makes the replay sample and dropout reproducible.
        """
        cfg = self.config
        spacy.util.fix_random_seed(cfg.random_seed if seed is None else seed)
        replay_ratio = replay_ratio if replay_ratio is not None else cfg.replay_ratio
        n_epochs = n_epochs or cfg.retrain_epochs
        learn_rate = learn_rate or cfg.retrain_learn_rate
        dropout = dropout or cfg.retrain_dropout
        patience = cfg.patience

        # 1. Load model checkpoint to fine-tune
        model_src = base_model_path or cfg.latest_model_dir
        if isinstance(model_src, (str, Path)) and Path(model_src).exists():
            model = EcommerceNERModel.load(model_src, config=cfg)
            logger.info(f"Loaded checkpoint from {model_src} for retraining.")
        else:
            logger.info("No checkpoint found at target path; creating from base model.")
            model = EcommerceNERModel.create_from_base(cfg.base_spacy_model, config=cfg)

        nlp = model.nlp

        # 2. Parse new human corrections / active learning examples
        new_examples = self._prepare_examples(nlp, new_annotations)
        if not new_examples:
            raise ValueError("No valid new annotations provided for retraining.")

        # 3. Exemplar Replay Buffer: Sample from historical data if available
        combined_examples: List[Example] = list(new_examples)
        historical_examples: List[Example] = []

        if historical_data is None:
            # Replay from gold once it exists, else from the silver bootstrap set.
            for candidate in (cfg.output_dir / "gold" / "gold_train.json",
                              cfg.output_dir / "silver_annotations_train.json"):
                if candidate.exists():
                    historical_data = candidate
                    logger.info(f"Replay buffer source: {candidate}")
                    break

        if historical_data is not None:
            historical_examples = self._prepare_examples(nlp, historical_data)

        n_replay_nominal = 0
        if historical_examples and replay_ratio > 0:
            n_replay_nominal = int(len(new_examples) * (replay_ratio / (1.0 - min(replay_ratio, 0.9))))
            n_replay = min(n_replay_nominal, len(historical_examples))
            if n_replay < n_replay_nominal:
                logger.info(
                    f"Exemplar Replay: only {len(historical_examples)} historical examples for a nominal "
                    f"{n_replay_nominal}; realised old share {n_replay / (n_replay + len(new_examples)):.3f} "
                    f"< replay_ratio {replay_ratio}."
                )
            if n_replay > 0:
                sampled_history = random.sample(historical_examples, n_replay)
                combined_examples.extend(sampled_history)
                logger.info(
                    f"Exemplar Replay: Mixed {len(new_examples)} new human annotations with "
                    f"{len(sampled_history)} historical replay samples (Total: {len(combined_examples)})."
                )

        # 4. Optimizer setup for fine-tuning
        optimizer = nlp.resume_training()
        optimizer.learn_rate = learn_rate

        # 5. Fine-tuning loop
        best_f1 = -1.0
        epochs_without_improvement = 0
        history: List[Dict[str, Any]] = []

        # Versioned output directory
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        version_dir = cfg.models_dir / f"ner_v_{timestamp}"
        latest_dir = Path(output_dir) if output_dir is not None else None

        for epoch in range(1, n_epochs + 1):
            random.seed(cfg.random_seed + epoch)
            random.shuffle(combined_examples)
            losses: Dict[str, float] = {}

            batches = minibatch(combined_examples, size=compounding(4.0, float(cfg.batch_size), 1.01))
            with nlp.select_pipes(enable=["ner"]):
                for batch in batches:
                    nlp.update(batch, drop=dropout, sgd=optimizer, losses=losses)

            ner_loss = losses.get("ner", 0.0)

            # Validation
            val_metrics = {}
            if val_data is not None:
                val_metrics = self.evaluate(model, val_data)
                val_f1 = val_metrics["ents_f"]
            else:
                val_f1 = 1.0 / (1.0 + ner_loss)

            epoch_summary = {
                "epoch": epoch,
                "loss": round(ner_loss, 4),
                "val_f1": val_f1,
                "val_metrics": val_metrics,
            }
            history.append(epoch_summary)
            logger.info(f"[Retrain] Epoch {epoch}/{n_epochs} - Loss: {ner_loss:.4f} | Val F1: {val_f1:.4f}")

            if val_f1 > best_f1:
                best_f1 = val_f1
                epochs_without_improvement = 0
                # Save model outside select_pipes so all pipes remain enabled in saved config
                model.save(
                    version_dir,
                    metadata={
                        "retrain_epoch": epoch,
                        "val_f1": best_f1,
                        "new_samples_count": len(new_examples),
                        "replay_samples_count": len(combined_examples) - len(new_examples),
                        "timestamp": timestamp,
                        "history": history,
                    },
                )
                if latest_dir is not None:
                    model.save(
                        latest_dir,
                        metadata={
                            "version": f"ner_v_{timestamp}",
                            "val_f1": best_f1,
                            "timestamp": timestamp,
                        },
                    )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    logger.info(
                        f"[Retrain] Early stopping triggered at epoch {epoch} after {patience} epochs without improvement."
                    )
                    break

        # Reload best saved model checkpoint from disk
        if version_dir.exists():
            model = EcommerceNERModel.load(version_dir, config=cfg)
        elif latest_dir is not None and latest_dir.exists():
            model = EcommerceNERModel.load(latest_dir, config=cfg)

        retrain_result = {
            "version": f"ner_v_{timestamp}",
            "version_dir": str(version_dir.resolve()),
            "latest_dir": str(latest_dir.resolve()) if latest_dir is not None else None,
            "best_f1": best_f1,
            "new_samples": len(new_examples),
            "total_training_samples": len(combined_examples),
            # Replay actually mixed in: capped by the history size, so the realised old share can be
            # below the nominal replay_ratio (e.g. early active-learning rounds).
            "replay_ratio": replay_ratio,
            "replay_samples": len(combined_examples) - len(new_examples),
            "replay_samples_nominal": n_replay_nominal,
            "replay_share": round((len(combined_examples) - len(new_examples)) / len(combined_examples), 4),
            "history": history,
        }
        return model, retrain_result
