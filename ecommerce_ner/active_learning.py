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
import shutil
import urllib.request
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Set, Tuple, Union

import spacy
from spacy.tokens import DocBin
from spacy.util import filter_spans

from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import AmazonProductsLoader, ProductRecord
from ecommerce_ner.embeddings import ActiveLearningCandidate, EmbeddingStore
from ecommerce_ner.model import EcommerceNERModel
from ecommerce_ner.trainer import EcommerceNERTrainer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 4: JSON annotations → spaCy DocBin
# ---------------------------------------------------------------------------

#: Studio actions that count as human-verified training data. ``skipped`` (and
#: any other action) is dropped; items without an ``action`` field are kept.
TRAINABLE_ACTIONS = ("approved", "corrected")
NON_TRAINABLE_PURPOSES = frozenset({"double_label_agreement"})


def filter_trainable(
    annotations: List[Dict[str, Any]],
    actions: Optional[Collection[str]] = TRAINABLE_ACTIONS,
) -> List[Dict[str, Any]]:
    """Keep items whose ``action`` is in ``actions`` (or that carry no action).

    Items labelled for an evaluation purpose (``purpose`` =
    ``double_label_agreement``: independent labels of gold items, used only to
    measure annotator agreement) are never trainable. ``actions=None`` disables
    the action filter only.
    """
    keep = [a for a in annotations if a.get("purpose") not in NON_TRAINABLE_PURPOSES]
    if actions is None:
        return keep
    return [a for a in keep if "action" not in a or a.get("action") in actions]


def annotations_to_docbin(
    annotations: Union[List[Dict[str, Any]], Path, str],
    output_path: Union[Path, str],
    nlp: Optional[spacy.language.Language] = None,
    actions: Optional[Collection[str]] = TRAINABLE_ACTIONS,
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
        actions:      Studio actions to keep (default approved / corrected;
                      ``skipped`` items are dropped). Items without an
                      ``action`` are always kept. ``None`` keeps everything.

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

    n_total = len(annotations)
    annotations = filter_trainable(annotations, actions)
    n_filtered = n_total - len(annotations)
    if not annotations:
        raise ValueError(
            f"No trainable annotations: all {n_total} items have an action outside {tuple(actions or ())}."
        )

    if nlp is None:
        nlp = spacy.blank("en")

    doc_bin = DocBin()
    n_added = 0
    n_skipped = 0
    n_spans_in = 0
    n_unaligned = 0
    n_overlap_dropped = 0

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

            n_spans_in += 1
            span = doc.char_span(start_char, end_char, label=label, alignment_mode="contract")
            if span is None:
                # Try expand alignment as fallback
                span = doc.char_span(start_char, end_char, label=label, alignment_mode="expand")
            if span is not None:
                spans.append(span)
            else:
                n_unaligned += 1
                logger.debug(
                    f"Could not align span [{start_char}:{end_char}] '{text[start_char:end_char]}' "
                    f"to token boundaries in: '{text[:60]}…'"
                )

        kept = filter_spans(spans)
        n_overlap_dropped += len(spans) - len(kept)
        doc.ents = kept
        doc_bin.add(doc)
        n_added += 1

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc_bin.to_disk(out)

    logger.info(
        f"annotations_to_docbin: wrote {n_added} docs to '{out}' "
        f"({n_skipped} items skipped due to empty text, {n_filtered} filtered by action)."
    )
    n_dropped = n_unaligned + n_overlap_dropped
    if n_dropped:
        logger.warning(
            f"annotations_to_docbin: dropped {n_dropped}/{n_spans_in} spans "
            f"({n_unaligned} could not be aligned to tokens, {n_overlap_dropped} overlapped another span)."
        )
    return out


def heldout_keys(output_dir: Union[str, Path]) -> Tuple[Set[str], Set[str]]:
    """ASINs and titles of the gold evaluation splits under ``<output_dir>/gold``.

    ``gold_dev*.json`` / ``gold_test*.json`` drive early stopping, the swap gate
    and reported F1, so their items must never enter an AL pool or a retraining
    set (otherwise model selection is done on training items).
    """
    asins: Set[str] = set()
    texts: Set[str] = set()
    gold = Path(output_dir) / "gold"
    for path in sorted(gold.glob("gold_dev*.json")) + sorted(gold.glob("gold_test*.json")):
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(f"Could not read held-out split {path}: {exc}")
            continue
        for item in items:
            if item.get("parent_asin"):
                asins.add(item["parent_asin"])
            if item.get("text"):
                texts.add(item["text"].strip())
    return asins, texts


def drop_heldout(
    annotations: List[Dict[str, Any]], output_dir: Union[str, Path]
) -> List[Dict[str, Any]]:
    """Remove annotations whose ASIN or text belongs to a gold dev / test split."""
    asins, texts = heldout_keys(output_dir)
    if not asins and not texts:
        return annotations
    keep = [a for a in annotations
            if a.get("parent_asin") not in asins and (a.get("text") or "").strip() not in texts]
    if len(keep) < len(annotations):
        logger.warning(
            f"Dropped {len(annotations) - len(keep)} annotations of held-out gold dev/test items "
            f"(they gate model selection and must not be trained on)."
        )
    return keep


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

    Note: the refresh always uses the Studio's own *hybrid* sampler over its
    cached records and overwrites ``active_learning_queue.json``.
    :meth:`ActiveLearningOrchestrator.run_cycle` therefore does not call it
    (the Studio reads the queue file the orchestrator writes on every request).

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


def ping_studio(host: str = "127.0.0.1", port: int = 8000, timeout: float = 5.0) -> Dict[str, Any]:
    """GET ``/api/stats`` on the running Studio (reachability check, no side effects).

    Raises:
        ConnectionError: If the Studio is not reachable.
    """
    url = f"http://{host}:{port}/api/stats"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise ConnectionError(f"Could not reach the Web Studio at {url}: {exc}") from exc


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
    strategy: str = "hybrid"
    gate_set: str = ""
    pre_per_label: Dict[str, Dict[str, float]] = field(default_factory=dict)
    post_per_label: Dict[str, Dict[str, float]] = field(default_factory=dict)
    ltr_feedback_rounds: int = 0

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

    def default_gate_path(self) -> Path:
        """Swap-gate / evaluation set: gold test when it exists, else silver test."""
        gold = self.config.output_dir / "gold" / "gold_test.spacy"
        return gold if gold.exists() else self.config.output_dir / "test.spacy"

    def default_val_path(self) -> Optional[Path]:
        """Early-stopping set for retraining: gold dev, else silver dev, else None."""
        for path in (self.config.output_dir / "gold" / "gold_dev.spacy", self.config.output_dir / "dev.spacy"):
            if path.exists():
                return path
        return None

    def ltr_state_path(self) -> Path:
        return self.config.output_dir / "ltr_state.json"

    def labelled_asins(self) -> Set[str]:
        """ASINs already in ``human_annotations.json`` (any action, incl. skipped)."""
        path = self.config.output_dir / "human_annotations.json"
        if not path.exists():
            return set()
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning(f"Could not read {path}: {exc}")
            return set()
        return {a["parent_asin"] for a in items if a.get("parent_asin")}

    def sample_pool(
        self,
        csv_path: Union[str, Path, None] = None,
        pool_size: int = 5000,
        n_samples: int = 50,
        uncertainty_weight: float = 0.6,
        diversity_weight: float = 0.4,
        queue_output: Optional[Union[str, Path]] = None,
        model_path: Optional[Union[str, Path]] = None,
        strategy: str = "hybrid",
        strategy_kwargs: Optional[Dict[str, Any]] = None,
        model_b_path: Optional[Union[str, Path]] = None,
        records: Optional[List[ProductRecord]] = None,
        exclude_asins: Optional[Collection[str]] = None,
    ) -> List[ActiveLearningCandidate]:
        """Step 1+2: Score unlabeled pool and return top-N candidates for ``strategy``.

        The pool never contains already-labelled items (``human_annotations.json``
        and ``exclude_asins``) or gold dev / test items (:func:`heldout_keys`):
        re-queueing labelled items makes deterministic strategies repeat the
        previous queue, and labelling held-out items leaks them into training.

        Args:
            csv_path:           Path to products.csv (defaults to ``PipelineConfig.data_csv_path``).
            pool_size:          Number of records to stream for uncertainty scoring.
            n_samples:          Annotation budget — number of candidates to return.
            uncertainty_weight: Blending weight for model uncertainty (hybrid).
            diversity_weight:   Blending weight for 768-d embedding diversity (hybrid).
            queue_output:       Where to write the candidate queue JSON. Defaults to
                                ``data_processed/active_learning_queue.json``.
            model_path:         Model to score with. Defaults to ``models/ner_latest``.
            strategy:           Any of ``al_strategies.AL_STRATEGIES``. ``ltr`` keeps
                                its learner state in ``data_processed/ltr_state.json``.
            strategy_kwargs:    Extra keyword arguments for the strategy.
            model_b_path:       Second checkpoint for ``committee`` (default: the
                                oldest ``ner_v_*`` next to the model).
            records:            Pre-loaded pool records (skips reading the CSV).
            exclude_asins:      Extra ASINs to keep out of the pool (e.g. the
                                annotations passed to :meth:`run_cycle`).

        Returns:
            Ranked list of :class:`ActiveLearningCandidate` objects.
        """
        from ecommerce_ner.al_strategies import OnlineLTRSampler, sample_candidates

        cfg = self.config
        csv_path = Path(csv_path or cfg.data_csv_path)
        queue_output = Path(queue_output or cfg.output_dir / "active_learning_queue.json")
        model_path = Path(model_path or cfg.latest_model_dir)
        kwargs = dict(strategy_kwargs or {})

        logger.info(
            f"[AL Cycle] Step 1+2 — Sampling {n_samples} candidates ({strategy}) from pool of {pool_size} records"
        )

        held_asins, held_texts = heldout_keys(cfg.output_dir)
        excluded = held_asins | self.labelled_asins() | set(exclude_asins or ())

        def eligible(r: ProductRecord) -> bool:
            return r.parent_asin not in excluded and r.title.strip() not in held_texts

        if records is None:
            # Stream until pool_size eligible records so the pool size stays
            # constant as labelled items accumulate.
            loader = AmazonProductsLoader(csv_path)
            records = []
            for r in loader.stream_records(load_embeddings=True):
                if eligible(r):
                    records.append(r)
                    if len(records) >= pool_size:
                        break
            logger.info(f"Loaded {len(records)} unlabelled, non-held-out records with 768d embeddings.")
        else:
            n_before = len(records)
            records = [r for r in records if eligible(r)]
            if len(records) < n_before:
                logger.info(f"[AL Cycle] Excluded {n_before - len(records)} labelled / held-out records from the pool.")

        model = EcommerceNERModel.load(model_path, config=cfg)
        model_b = None
        if strategy == "committee":
            if model_b_path is None:
                versions = sorted(model_path.parent.glob("ner_v_*"))
                if not versions:
                    raise ValueError("committee strategy needs model_b_path (no ner_v_* checkpoints found).")
                model_b_path = versions[0]
            model_b = EcommerceNERModel.load(model_b_path, config=cfg)
        ltr = None
        if strategy == "ltr":
            state = self.ltr_state_path()
            ltr_kw = {k: v for k, v in kwargs.items()
                      if k in ("surrogate", "k", "slate_size", "n_pca", "eta0", "gamma0", "radius",
                               "max_relevance", "practical_denominator", "beam_width", "random_state")}
            ltr = OnlineLTRSampler.load(state, model) if state.exists() else OnlineLTRSampler(model, **ltr_kw)
            if ltr.pending_asins:
                logger.warning(f"[AL Cycle] Discarding {len(ltr.pending_asins)} LTR rounds that never got feedback.")
                ltr._pending = []
            kwargs = {"ltr_sampler": ltr, "text_field": kwargs.get("text_field", "title")}

        if strategy == "hybrid":
            candidates = EmbeddingStore(records).sample_active_learning_pool(
                model=model,
                n_samples=n_samples,
                uncertainty_weight=uncertainty_weight,
                diversity_weight=diversity_weight,
            )
        else:
            candidates = sample_candidates(strategy, model, records, n_samples, model_b=model_b,
                                           config=cfg, **kwargs)
        if ltr is not None:
            ltr.save(self.ltr_state_path())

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
                "strategy": strategy,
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

    def apply_ltr_feedback(
        self,
        annotations: List[Dict[str, Any]],
        queue_path: Union[str, Path],
        model_path: Optional[Union[str, Path]] = None,
    ) -> int:
        """Feed the LTR sampler the relevance of its last batch.

        Relevance of an item = corrections the annotator made to the queue's
        pre-annotation (``count_corrections``). Only items of the pending
        top-k rounds are revealed. Returns the number of LTR rounds updated.
        """
        from ecommerce_ner.al_strategies import OnlineLTRSampler, count_corrections

        state, queue_path = self.ltr_state_path(), Path(queue_path)
        if not state.exists() or not queue_path.exists():
            return 0
        model = EcommerceNERModel.load(Path(model_path or self.config.latest_model_dir), config=self.config)
        ltr = OnlineLTRSampler.load(state, model)
        preds = {q["parent_asin"]: q.get("model_predictions", [])
                 for q in json.loads(queue_path.read_text(encoding="utf-8"))}
        wanted = set(ltr.pending_asins)
        relevance = {a["parent_asin"]: count_corrections(preds[a["parent_asin"]], a.get("entities", []))
                     for a in filter_trainable(annotations)
                     if a.get("parent_asin") in wanted and a.get("parent_asin") in preds}
        used = ltr.feedback(relevance)
        ltr.save(state)
        logger.info(f"[AL Cycle] LTR feedback: {used} rounds updated from {len(relevance)} labelled items.")
        return used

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
        strategy: str = "hybrid",
        strategy_kwargs: Optional[Dict[str, Any]] = None,
        model_b_path: Optional[Union[str, Path]] = None,
        gate_data: Optional[Union[str, Path]] = None,
        val_data: Optional[Union[str, Path]] = None,
        records: Optional[List[ProductRecord]] = None,
    ) -> CycleResult:
        """Run a complete active learning cycle (Steps 1–6).

        Steps executed:
            1. Load unlabeled pool and run inference (uncertainty scoring).
            2. Select candidates with ``strategy`` (default: the hybrid
               uncertainty + 768-d diversity sampler).
            3. Save candidate queue JSON; optionally POST to Studio.
            4. Convert provided ``annotations`` (approved / corrected only)
               → ``new_annotations.spacy`` DocBin.
            5. Retrain model with exemplar replay buffer (early stopping on
               ``val_data``, default gold dev).
            6. Evaluate on ``gate_data`` (default gold test, else silver test)
               with per-label F1; swap model if F1 improved.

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
            push_to_studio:      If ``True``, make the running Studio serve this
                                 queue: copy it to ``<output_dir>/active_learning_queue.json``
                                 (which the Studio reads on every request) and
                                 check that the Studio is reachable. The Studio's
                                 hybrid ``/api/candidates/refresh`` is NOT called,
                                 so the chosen strategy's queue is kept.
            studio_host:         Studio host for the POST request.
            studio_port:         Studio port for the POST request.
            min_f1_improvement:  Minimum F1 delta required to swap the model.
                                 Set to ``0.0`` to swap whenever the new model is better.
            strategy:            AL query strategy (``al_strategies.AL_STRATEGIES``).
                                 With ``ltr``, the annotations first update the
                                 learner (relevance = corrections to the previous
                                 queue's pre-annotations).
            strategy_kwargs:     Extra strategy keyword arguments.
            model_b_path:        Second checkpoint for ``committee``.
            gate_data:           Swap-gate evaluation set (default gold test).
            val_data:            Early-stopping set for retraining (default gold dev).
            records:             Pre-loaded pool records (skips reading the CSV).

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

        ann_list: Optional[List[Dict[str, Any]]] = None
        if annotations is not None:
            ann_list = annotations  # type: ignore[assignment]
            if isinstance(annotations, (str, Path)):
                ann_path = Path(annotations)
                if not ann_path.exists():
                    raise FileNotFoundError(f"Annotations file not found: {ann_path.resolve()}")
                ann_list = json.loads(ann_path.read_text(encoding="utf-8"))

        # LTR learns from the corrections made to the queue it produced last
        # cycle, so read that queue before it is overwritten.
        ltr_rounds = 0
        if strategy == "ltr" and ann_list is not None:
            ltr_rounds = self.apply_ltr_feedback(ann_list, queue_output, model_path)

        # ------------------------------------------------------------------
        # Steps 1+2: Sample candidates with the chosen strategy
        # ------------------------------------------------------------------
        candidates = self.sample_pool(
            csv_path=csv_path,
            pool_size=pool_size,
            n_samples=n_samples,
            uncertainty_weight=uncertainty_weight,
            diversity_weight=diversity_weight,
            queue_output=queue_output,
            model_path=model_path,
            strategy=strategy,
            strategy_kwargs=strategy_kwargs,
            model_b_path=model_b_path,
            records=records,
            exclude_asins={a.get("parent_asin") for a in ann_list or [] if a.get("parent_asin")},
        )

        # ------------------------------------------------------------------
        # Step 3: Optionally push to Studio
        # ------------------------------------------------------------------
        # The Studio reads <output_dir>/active_learning_queue.json on every
        # /api/sample/next, so publishing the file IS the push. Never POST
        # /api/candidates/refresh here: it would replace this strategy's queue
        # with the Studio's own hybrid picks (and orphan pending LTR rounds).
        if push_to_studio:
            studio_queue = cfg.output_dir / "active_learning_queue.json"
            if queue_output.resolve() != studio_queue.resolve():
                shutil.copyfile(queue_output, studio_queue)
            try:
                ping_studio(host=studio_host, port=studio_port)
                logger.info(f"[AL Cycle] Studio will serve the {strategy} queue from {studio_queue}")
            except ConnectionError as exc:
                logger.warning(f"[AL Cycle] Studio not reachable (non-fatal; queue written to {studio_queue}): {exc}")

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
                strategy=strategy,
                ltr_feedback_rounds=ltr_rounds,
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
            drop_heldout(ann_list or [], cfg.output_dir),
            output_path=docbin_output,
            nlp=baseline_model.nlp if baseline_model is not None else None,
        )

        # ------------------------------------------------------------------
        # Step 5: Evaluate pre-retrain baseline F1
        # ------------------------------------------------------------------
        test_path = Path(gate_data) if gate_data is not None else self.default_gate_path()
        val_path = Path(val_data) if val_data is not None else self.default_val_path()
        pre_f1 = 0.0
        pre_per_label: Dict[str, Dict[str, float]] = {}
        if test_path.exists() and baseline_model is not None:
            try:
                pre_metrics = self._trainer.evaluate(baseline_model, test_path)
                pre_f1 = pre_metrics["ents_f"]
                pre_per_label = pre_metrics.get("ents_per_type", {})
                logger.info(f"[AL Cycle] Pre-retrain F1 on {test_path.name}: {pre_f1:.4f}")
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
            val_data=val_path,
            output_dir=None,
        )

        # ------------------------------------------------------------------
        # Step 6: Evaluate new model and decide swap
        # ------------------------------------------------------------------
        post_f1 = retrain_res.get("best_f1", 0.0)
        post_per_label: Dict[str, Dict[str, float]] = {}
        if test_path.exists():
            try:
                post_metrics = self._trainer.evaluate(retrained_model, test_path)
                post_f1 = post_metrics["ents_f"]
                post_per_label = post_metrics.get("ents_per_type", {})
                logger.info(f"[AL Cycle] Post-retrain F1 on {test_path.name}: {post_f1:.4f}")
                for label, sc in sorted(post_per_label.items()):
                    before = pre_per_label.get(label, {}).get("f", 0.0)
                    logger.info(f"[AL Cycle]   {label:18s} F1 {before:.4f} → {sc['f']:.4f}")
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
                    "gate_set": str(test_path),
                    "per_label": post_per_label,
                    "strategy": strategy,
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
            strategy=strategy,
            gate_set=str(test_path),
            pre_per_label=pre_per_label,
            post_per_label=post_per_label,
            ltr_feedback_rounds=ltr_rounds,
        )
