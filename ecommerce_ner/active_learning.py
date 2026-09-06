"""Active learning pipeline utilities: DocBin converter, Studio queue injection, and cycle orchestrator.

This module provides the operational glue that connects the active learning sampler
(embeddings.py) and the retraining engine (trainer.py) into a full, repeatable cycle:

    Step 1+2: Sample uncertain & diverse candidates from the unlabeled pool.
    Step 3:   Optionally push the candidate queue to the running Web Studio.
    Step 4:   Convert human-approved JSON annotations → spaCy DocBin (.spacy).
    Step 5:   Incrementally retrain with exemplar replay (delegated to trainer.py).
    Step 6:   Evaluate on held-out test set, decide model swap, prepare next cycle.
"""

import json
import logging
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import spacy
from spacy.tokens import DocBin
from spacy.util import filter_spans

from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import AmazonProductsLoader
from ecommerce_ner.embeddings import ActiveLearningCandidate, EmbeddingStore
from ecommerce_ner.model import EcommerceNERModel
from ecommerce_ner.trainer import EcommerceNERTrainer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 4: JSON annotations → spaCy DocBin
# ---------------------------------------------------------------------------

def annotations_to_docbin(
    annotations: Union[List[Dict[str, Any]], Path, str],
    output_path: Union[Path, str],
    nlp: Optional[spacy.language.Language] = None,
) -> Path:
    """Convert human-verified JSON annotations to a spaCy DocBin file (.spacy).

    This is the Step 4 converter in the active learning loop.  It consumes the
    same JSON schema that the Web Studio produces:

    .. code-block:: json

        [
          {
            "text": "Spigen Tough Armor Case for iPhone 14 Pro",
            "entities": [[0, 6, "BRAND"], [28, 44, "COMPATIBLE_DEVICE"]]
          }
        ]

    The ``entities`` field may contain either ``[start, end, label]`` triples
    or ``{"start": int, "end": int, "label": str}`` dicts — both formats are
    handled.  Overlapping spans are resolved via spaCy's ``filter_spans``.

    Args:
        annotations: Either a list of annotation dicts, or a path to a JSON file.
        output_path:  Destination ``.spacy`` file path.
        nlp:          Optional spaCy Language object to use for tokenisation.
                      Defaults to ``spacy.blank("en")``.  Pass the ``nlp`` of the
                      model that will train on this DocBin — gold docs must be
                      tokenized identically to pred docs, or NER trains on
                      misaligned spans (only safe to omit when the model uses
                      the stock English tokenizer).

    Returns:
        Path to the written ``.spacy`` file.

    Raises:
        ValueError: If ``annotations`` resolves to an empty list.
    """
    if isinstance(annotations, (str, Path)):
        ann_path = Path(annotations)
        if not ann_path.exists():
            raise FileNotFoundError(f"Annotations file not found: {ann_path.resolve()}")
        with open(ann_path, "r", encoding="utf-8") as f:
            annotations = json.load(f)

    if not annotations:
        raise ValueError("annotations list is empty — nothing to convert.")

    if nlp is None:
        nlp = spacy.blank("en")

    doc_bin = DocBin()
    n_added = 0
    n_skipped = 0

    for item in annotations:
        text: str = item.get("text", "").strip()
        if not text:
            n_skipped += 1
            continue

        raw_entities = item.get("entities", [])
        doc = nlp.make_doc(text)
        spans = []

        for ent in raw_entities:
            if isinstance(ent, (list, tuple)) and len(ent) >= 3:
                start_char, end_char, label = int(ent[0]), int(ent[1]), str(ent[2])
            elif isinstance(ent, dict):
                start_char = int(ent.get("start", ent.get("start_char", 0)))
                end_char = int(ent.get("end", ent.get("end_char", 0)))
                label = str(ent.get("label", ""))
            else:
                logger.warning(f"Unrecognised entity format: {ent!r} — skipping span.")
                continue

            span = doc.char_span(start_char, end_char, label=label, alignment_mode="contract")
            if span is None:
                # Try expand alignment as fallback
                span = doc.char_span(start_char, end_char, label=label, alignment_mode="expand")
            if span is not None:
                spans.append(span)
            else:
                logger.debug(
                    f"Could not align span [{start_char}:{end_char}] '{text[start_char:end_char]}' "
                    f"to token boundaries in: '{text[:60]}…'"
                )

        doc.ents = filter_spans(spans)
        doc_bin.add(doc)
        n_added += 1

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc_bin.to_disk(out)

    logger.info(
        f"annotations_to_docbin: wrote {n_added} docs to '{out}' "
        f"({n_skipped} items skipped due to empty text)."
    )
    return out


# ---------------------------------------------------------------------------
# Step 3: Push candidate queue to running Web Studio
# ---------------------------------------------------------------------------

def push_candidates_to_studio(
    n_samples: int = 30,
    host: str = "127.0.0.1",
    port: int = 8000,
    timeout: float = 10.0,
) -> Dict[str, Any]:
    """Programmatically refresh the active learning queue in the Web Studio.

    Issues a POST to ``/api/candidates/refresh?n_samples=<n>`` on the running
    Studio server.  The Studio will re-score the cached product records using
    the current model and write a fresh queue file.

    Args:
        n_samples: Number of candidates to request.
        host:      Studio host (default ``127.0.0.1``).
        port:      Studio port (default ``8000``).
        timeout:   Request timeout in seconds.

    Returns:
        Parsed JSON response from the Studio endpoint.

    Raises:
        ConnectionError: If the Studio is not reachable.
        RuntimeError:    If the Studio returns a non-200 status.
    """
    url = f"http://{host}:{port}/api/candidates/refresh?n_samples={n_samples}"
    logger.info(f"Pushing {n_samples} candidates to Studio at {url}")

    try:
        req = urllib.request.Request(url, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(
                    f"Studio returned HTTP {resp.status} for POST {url}"
                )
            body = resp.read().decode("utf-8")
            result: Dict[str, Any] = json.loads(body)
            logger.info(f"Studio refresh response: {result}")
            return result
    except urllib.error.URLError as exc:
        raise ConnectionError(
            f"Could not reach the Web Studio at {url}. "
            f"Make sure it is running with 'ecommerce-ner studio'. Error: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Step 6: Cycle result container
# ---------------------------------------------------------------------------

@dataclass
class CycleResult:
    """Summary of a completed active learning cycle."""

    cycle_number: int
    version: str
    new_samples: int
    total_training_samples: int
    pre_retrain_f1: float
    post_retrain_f1: float
    f1_delta: float
    model_swapped: bool
    queue_path: str
    docbin_path: str
    history: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Coerce numpy scalar types to plain Python primitives so that
        # isinstance checks and JSON serialisation work as expected.
        self.pre_retrain_f1 = float(self.pre_retrain_f1)
        self.post_retrain_f1 = float(self.post_retrain_f1)
        self.f1_delta = float(self.f1_delta)
        self.model_swapped = bool(self.model_swapped)

    def __str__(self) -> str:  # noqa: D401
        swap_str = "✔ swapped" if self.model_swapped else "✘ not swapped (no improvement)"
        return (
            f"[Cycle {self.cycle_number}] version={self.version} | "
            f"F1: {self.pre_retrain_f1:.4f} → {self.post_retrain_f1:.4f} "
            f"(Δ {self.f1_delta:+.4f}) | model {swap_str} | "
            f"new_samples={self.new_samples}"
        )


# ---------------------------------------------------------------------------
# Step 1-6: Full cycle orchestrator
# ---------------------------------------------------------------------------

class ActiveLearningOrchestrator:
    """Orchestrates the complete 6-step active learning cycle.

    Typical usage (CLI-driven, automated):

    .. code-block:: python

        orchestrator = ActiveLearningOrchestrator(config=PipelineConfig())
        result = orchestrator.run_cycle(
            csv_path="products.csv",
            pool_size=5000,
            n_samples=500,
            # Pass pre-collected human annotations directly:
            annotations="data_processed/human_annotations.json",
            replay_ratio=0.25,
            n_epochs=6,
        )
        print(result)

    If ``annotations`` is *not* provided the orchestrator runs Steps 1–3 only
    (sampling + optional Studio push) and then waits for human annotations
    to be provided in a subsequent cycle call.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.config.ensure_directories()
        self._trainer = EcommerceNERTrainer(config=self.config)
        self._cycle_count = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def sample_pool(
        self,
        csv_path: Union[str, Path, None] = None,
        pool_size: int = 5000,
        n_samples: int = 50,
        uncertainty_weight: float = 0.6,
        diversity_weight: float = 0.4,
        queue_output: Optional[Union[str, Path]] = None,
        model_path: Optional[Union[str, Path]] = None,
    ) -> List[ActiveLearningCandidate]:
        """Step 1+2: Score unlabeled pool and return top-N uncertain+diverse candidates.

        Args:
            csv_path:           Path to products.csv (defaults to ``PipelineConfig.data_csv_path``).
            pool_size:          Number of records to stream for uncertainty scoring.
            n_samples:          Annotation budget — number of candidates to return.
            uncertainty_weight: Blending weight for model uncertainty.
            diversity_weight:   Blending weight for 768-d embedding diversity.
            queue_output:       Where to write the candidate queue JSON. Defaults to
                                ``data_processed/active_learning_queue.json``.
            model_path:         Model to score with. Defaults to ``models/ner_latest``.

        Returns:
            Ranked list of :class:`ActiveLearningCandidate` objects.
        """
        cfg = self.config
        csv_path = Path(csv_path or cfg.data_csv_path)
        queue_output = Path(queue_output or cfg.output_dir / "active_learning_queue.json")
        model_path = Path(model_path or cfg.latest_model_dir)

        logger.info(
            f"[AL Cycle] Step 1+2 — Sampling {n_samples} candidates from pool of {pool_size} records"
        )

        loader = AmazonProductsLoader(csv_path)
        records = loader.load_batch(n_samples=pool_size, load_embeddings=True)
        logger.info(f"Loaded {len(records)} records with 768d embeddings.")

        model = EcommerceNERModel.load(model_path, config=cfg)
        emb_store = EmbeddingStore(records)

        candidates = emb_store.sample_active_learning_pool(
            model=model,
            n_samples=n_samples,
            uncertainty_weight=uncertainty_weight,
            diversity_weight=diversity_weight,
        )

        # Export candidate queue JSON (Step 3 pre-annotation format)
        export_data = [
            {
                "parent_asin": c.parent_asin,
                "text": c.text,
                "brand_hint": c.brand,
                "category": c.category,
                "uncertainty_score": c.uncertainty_score,
                "diversity_score": c.diversity_score,
                "combined_priority": c.combined_priority,
                "model_predictions": c.model_predictions,
            }
            for c in candidates
        ]
        queue_output.parent.mkdir(parents=True, exist_ok=True)
        with open(queue_output, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2)

        logger.info(
            f"[AL Cycle] Wrote {len(candidates)} candidates to queue: {queue_output}"
        )
        return candidates

    def run_cycle(
        self,
        csv_path: Union[str, Path, None] = None,
        pool_size: int = 5000,
        n_samples: int = 50,
        uncertainty_weight: float = 0.6,
        diversity_weight: float = 0.4,
        annotations: Optional[Union[List[Dict[str, Any]], Path, str]] = None,
        replay_ratio: Optional[float] = None,
        n_epochs: Optional[int] = None,
        queue_output: Optional[Union[str, Path]] = None,
        docbin_output: Optional[Union[str, Path]] = None,
        model_path: Optional[Union[str, Path]] = None,
        push_to_studio: bool = False,
        studio_host: str = "127.0.0.1",
        studio_port: int = 8000,
        min_f1_improvement: float = 0.0,
    ) -> CycleResult:
        """Run a complete active learning cycle (Steps 1–6).

        Steps executed:
            1. Load unlabeled pool and run inference (uncertainty scoring).
            2. K-Means++ diversity sampling on 768-d embeddings.
            3. Save candidate queue JSON; optionally POST to Studio.
            4. Convert provided ``annotations`` → ``new_annotations.spacy`` DocBin.
            5. Retrain model with exemplar replay buffer.
            6. Evaluate on held-out test set; swap model if F1 improved.

        If ``annotations`` is ``None``, the method executes Steps 1–3 only and
        returns a partial :class:`CycleResult` with ``model_swapped=False`` and
        zeroed F1 deltas.  You can call :meth:`run_cycle` again later once
        annotations have been collected, passing ``annotations`` directly.

        Args:
            csv_path:            Path to products.csv.
            pool_size:           Number of records to score for uncertainty.
            n_samples:           Annotation budget (K in the guide).
            uncertainty_weight:  Blending weight for model uncertainty score.
            diversity_weight:    Blending weight for 768-d diversity score.
            annotations:         Human-approved annotations (JSON list or file path).
            replay_ratio:        Exemplar replay fraction (default from config).
            n_epochs:            Retraining epochs (default from config).
            queue_output:        Path for the candidate queue JSON.
            docbin_output:       Path for the converted ``.spacy`` file.
            model_path:          Base model checkpoint to fine-tune.
            push_to_studio:      If ``True``, POST the candidate queue to the Studio.
            studio_host:         Studio host for the POST request.
            studio_port:         Studio port for the POST request.
            min_f1_improvement:  Minimum F1 delta required to swap the model.
                                 Set to ``0.0`` to swap whenever the new model is better.

        Returns:
            :class:`CycleResult` dataclass summarising the cycle.
        """
        self._cycle_count += 1
        cfg = self.config
        model_path = Path(model_path or cfg.latest_model_dir)
        queue_output = Path(queue_output or cfg.output_dir / "active_learning_queue.json")
        docbin_output = Path(
            docbin_output
            or cfg.output_dir / f"new_annotations_cycle_{self._cycle_count}.spacy"
        )

        # ------------------------------------------------------------------
        # Steps 1+2: Sample uncertain & diverse candidates
        # ------------------------------------------------------------------
        candidates = self.sample_pool(
            csv_path=csv_path,
            pool_size=pool_size,
            n_samples=n_samples,
            uncertainty_weight=uncertainty_weight,
            diversity_weight=diversity_weight,
            queue_output=queue_output,
            model_path=model_path,
        )

        # ------------------------------------------------------------------
        # Step 3: Optionally push to Studio
        # ------------------------------------------------------------------
        if push_to_studio:
            try:
                push_candidates_to_studio(
                    n_samples=n_samples,
                    host=studio_host,
                    port=studio_port,
                )
            except (ConnectionError, RuntimeError) as exc:
                logger.warning(f"[AL Cycle] Studio push failed (non-fatal): {exc}")

        # ------------------------------------------------------------------
        # Steps 4-6: Only if annotations have been collected
        # ------------------------------------------------------------------
        if annotations is None:
            logger.info(
                "[AL Cycle] No annotations provided — Steps 4–6 deferred. "
                "Re-run with `annotations=` once human labeling is complete."
            )
            return CycleResult(
                cycle_number=self._cycle_count,
                version="pending",
                new_samples=0,
                total_training_samples=0,
                pre_retrain_f1=0.0,
                post_retrain_f1=0.0,
                f1_delta=0.0,
                model_swapped=False,
                queue_path=str(queue_output),
                docbin_path=str(docbin_output),
            )

        # Load the base model once: the DocBin converter must tokenize gold docs
        # with the SAME tokenizer as the model that will consume them (otherwise
        # pred/gold tokenization diverges inside spaCy Examples and NER trains on
        # misaligned spans). The same instance is reused for the pre-retrain eval.
        baseline_model: Optional[EcommerceNERModel] = None
        if model_path.exists():
            try:
                baseline_model = EcommerceNERModel.load(model_path, config=cfg)
            except Exception as exc:
                logger.warning(f"[AL Cycle] Could not load base model from {model_path}: {exc}")

        # ------------------------------------------------------------------
        # Step 4: Convert JSON annotations → DocBin
        # ------------------------------------------------------------------
        logger.info("[AL Cycle] Step 4 — Converting annotations to DocBin")
        annotations_to_docbin(
            annotations,
            output_path=docbin_output,
            nlp=baseline_model.nlp if baseline_model is not None else None,
        )

        # ------------------------------------------------------------------
        # Step 5: Evaluate pre-retrain baseline F1
        # ------------------------------------------------------------------
        test_path = cfg.output_dir / "test.spacy"
        pre_f1 = 0.0
        if test_path.exists() and baseline_model is not None:
            try:
                pre_metrics = self._trainer.evaluate(baseline_model, test_path)
                pre_f1 = pre_metrics["ents_f"]
                logger.info(f"[AL Cycle] Pre-retrain test F1: {pre_f1:.4f}")
            except Exception as exc:
                logger.warning(f"[AL Cycle] Pre-retrain evaluation failed: {exc}")

        # ------------------------------------------------------------------
        # Step 5 cont.: Incremental retraining with exemplar replay
        # ------------------------------------------------------------------
        logger.info("[AL Cycle] Step 5 — Retraining with exemplar replay buffer")
        retrained_model, retrain_res = self._trainer.retrain(
            new_annotations=docbin_output,
            base_model_path=model_path,
            replay_ratio=replay_ratio,
            n_epochs=n_epochs,
            val_data=cfg.output_dir / "dev.spacy" if (cfg.output_dir / "dev.spacy").exists() else None,
            output_dir=None,
        )

        # ------------------------------------------------------------------
        # Step 6: Evaluate new model and decide swap
        # ------------------------------------------------------------------
        post_f1 = retrain_res.get("best_f1", 0.0)
        if test_path.exists():
            try:
                post_metrics = self._trainer.evaluate(retrained_model, test_path)
                post_f1 = post_metrics["ents_f"]
                logger.info(f"[AL Cycle] Post-retrain test F1: {post_f1:.4f}")
            except Exception as exc:
                logger.warning(f"[AL Cycle] Post-retrain evaluation failed: {exc}")

        f1_delta = post_f1 - pre_f1
        model_swapped = f1_delta >= min_f1_improvement

        if model_swapped:
            # Promote retrained model to latest_dir / model_path
            retrained_model.save(
                model_path,
                metadata={
                    "version": retrain_res["version"],
                    "pre_retrain_f1": pre_f1,
                    "val_f1": post_f1,
                    "f1_delta": f1_delta,
                },
            )
            logger.info(
                f"[AL Cycle] ✔ Model swapped → {retrain_res['version']} "
                f"(F1: {pre_f1:.4f} → {post_f1:.4f}, Δ {f1_delta:+.4f})"
            )
        else:
            logger.warning(
                f"[AL Cycle] ✘ Model NOT swapped — F1 did not meet improvement threshold "
                f"(F1: {pre_f1:.4f} → {post_f1:.4f}, Δ {f1_delta:+.4f}, "
                f"threshold={min_f1_improvement})"
            )

        return CycleResult(
            cycle_number=self._cycle_count,
            version=retrain_res["version"],
            new_samples=retrain_res["new_samples"],
            total_training_samples=retrain_res["total_training_samples"],
            pre_retrain_f1=round(pre_f1, 4),
            post_retrain_f1=round(post_f1, 4),
            f1_delta=round(f1_delta, 4),
            model_swapped=model_swapped,
            queue_path=str(queue_output),
            docbin_path=str(docbin_output),
            history=retrain_res.get("history", []),
        )
