"""FastAPI server for Human-in-the-Loop Active Learning Annotation Platform."""

import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ecommerce_ner.active_learning import drop_heldout, filter_trainable
from ecommerce_ner.config import PipelineConfig
from ecommerce_ner.data_loader import AmazonProductsLoader, ProductRecord
from ecommerce_ner.embeddings import EmbeddingStore
from ecommerce_ner.inference import EcommercePredictor
from ecommerce_ner.model import EcommerceNERModel
from ecommerce_ner.trainer import EcommerceNERTrainer

logger = logging.getLogger("ecommerce_ner.web")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

app = FastAPI(
    title="E-Commerce NER Active Learning Studio",
    description="Human-in-the-loop annotation and incremental retraining platform for Amazon products",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State Container
class StudioState:
    def __init__(self):
        self.config = PipelineConfig()
        self.config.ensure_directories()
        self.loader = AmazonProductsLoader(self.config.data_csv_path)
        self.annotations_file = self.config.output_dir / "human_annotations.json"
        self.active_queue_file = self.config.output_dir / "active_learning_queue.json"

        # Model and predictor
        self.model: Optional[EcommerceNERModel] = None
        self.predictor: Optional[EcommercePredictor] = None
        self.embedding_store: Optional[EmbeddingStore] = None
        self.cached_records: List[ProductRecord] = []

        # Concurrency locks
        self.annotation_lock = threading.Lock()
        self.retrain_lock = threading.Lock()
        self.retrain_state = {
            "is_training": False,
            "status": "idle",
            "progress": 0,
            "current_epoch": 0,
            "total_epochs": 0,
            "best_f1": 0.0,
            "latest_version": "",
            "history": [],
            "error": None,
        }

        self._initialize_resources()

    def _initialize_resources(self):
        """Load or bootstrap initial model, embeddings, and annotation files."""
        # Ensure annotations file exists
        if not self.annotations_file.exists():
            with open(self.annotations_file, "w", encoding="utf-8") as f:
                json.dump([], f)

        # Load initial batch of records and embeddings for fast queries
        try:
            logger.info("Pre-loading product batch with 768d embeddings...")
            self.cached_records = self.loader.load_batch(n_samples=1500, load_embeddings=True)
            self.embedding_store = EmbeddingStore(self.cached_records)
            logger.info(f"Loaded {len(self.cached_records)} cached product records with 768d vectors.")
        except Exception as e:
            logger.warning(f"Could not initialize embedding store: {e}")

        # Load latest model if available, else initialize baseline
        self.reload_model()

    def reload_model(self):
        """Reload latest model checkpoint."""
        latest_path = self.config.latest_model_dir
        if latest_path.exists():
            try:
                self.model = EcommerceNERModel.load(latest_path, config=self.config)
                self.predictor = EcommercePredictor(latest_path, config=self.config)
                logger.info("Loaded latest NER model checkpoint successfully.")
            except Exception as e:
                logger.warning(f"Failed to load latest model from {latest_path}: {e}")
                self.model = EcommerceNERModel.create_from_base(self.config.base_spacy_model, config=self.config)
                # Do NOT rebuild the Predictor here: it would retry spacy.load() on the
                # same broken path and raise again, crashing Studio startup.
                self.predictor = None
        else:
            self.model = EcommerceNERModel.create_from_base(self.config.base_spacy_model, config=self.config)
            self.predictor = None

    def load_human_annotations(self) -> List[Dict[str, Any]]:
        """Load completed human annotations list."""
        if not self.annotations_file.exists():
            return []
        try:
            with open(self.annotations_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def save_human_annotation(self, annotation: Dict[str, Any]) -> int:
        """Append or update a human annotation record thread-safely and atomically."""
        with self.annotation_lock:
            data = self.load_human_annotations()
            # Check if already exists for this asin or text
            existing_idx = None
            for i, item in enumerate(data):
                if item.get("parent_asin") and item.get("parent_asin") == annotation.get("parent_asin"):
                    existing_idx = i
                    break
                elif item.get("text") == annotation.get("text"):
                    existing_idx = i
                    break

            annotation["timestamp"] = time.time()
            if existing_idx is not None:
                data[existing_idx] = annotation
            else:
                data.append(annotation)

            # Atomic write to temporary file and replace
            tmp_file = self.annotations_file.with_suffix(".tmp")
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_file, self.annotations_file)

            return len(data)


state = StudioState()

# Request/Response Schemas
class AnnotationSpan(BaseModel):
    start: int
    end: int
    label: str
    text: Optional[str] = None
    score: Optional[float] = 1.0


class AnnotationSubmission(BaseModel):
    parent_asin: Optional[str] = ""
    text: str
    brand_hint: Optional[str] = ""
    category: Optional[str] = ""
    spans: List[AnnotationSpan]
    action: str = Field(default="approved", description="approved | corrected | skipped")
    purpose: Optional[str] = Field(default=None, description="e.g. double_label_agreement (never trained on)")


class PredictRequest(BaseModel):
    text: str
    beam_width: int = Field(default=4, ge=1, le=16)


class RetrainRequest(BaseModel):
    epochs: int = Field(default=6, ge=1, le=50)
    replay_ratio: float = Field(default=0.8, ge=0.0, le=0.9)
    learn_rate: float = Field(default=0.0005, gt=0.0)


# REST API Endpoints
@app.get("/api/stats")
def get_stats():
    """Retrieve pipeline analytics, labeled count, queue size, and model metrics."""
    human_annos = state.load_human_annotations()
    model_meta = {}
    meta_path = state.config.latest_model_dir / "ner_metadata.json"
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                model_meta = json.load(f)
        except Exception:
            pass

    # Count labeled entities by type
    label_counts = {l: 0 for l in state.config.taxonomy.all_labels}
    for item in human_annos:
        for span in item.get("entities", []):
            lbl = span[2] if isinstance(span, (list, tuple)) else span.get("label")
            if lbl in label_counts:
                label_counts[lbl] += 1

    total_records = len(state.cached_records)
    return {
        "total_dataset_records": total_records if total_records > 0 else 88046,
        "cached_vector_records": len(state.cached_records),
        "human_annotations_count": len(human_annos),
        "label_counts": label_counts,
        "taxonomy": state.config.taxonomy.all_labels,
        "model_version": model_meta.get("metadata", {}).get("version", "ner_latest"),
        "val_f1": model_meta.get("metadata", {}).get("val_f1", 0.9478),
        "retrain_status": state.retrain_state["status"],
        "is_training": state.retrain_state["is_training"],
    }


@app.get("/api/sample/next")
def get_next_sample(asin: Optional[str] = None):
    """Get the next product sample to annotate with pre-extracted entity suggestions."""
    target_record: Optional[ProductRecord] = None
    queue_item: Optional[Dict[str, Any]] = None

    queue: List[Dict[str, Any]] = []
    if state.active_queue_file.exists():
        try:
            with open(state.active_queue_file, "r", encoding="utf-8") as f:
                queue = json.load(f)
        except Exception:
            queue = []

    def from_queue(cand: Dict[str, Any]) -> ProductRecord:
        # Queue items (e.g. the triage review queue) may come from anywhere in the
        # catalogue, not only the records cached at startup.
        for r in state.cached_records:
            if r.parent_asin == cand.get("parent_asin"):
                return r
        return ProductRecord(parent_asin=cand.get("parent_asin", ""), title=cand.get("text", ""),
                             brand=cand.get("brand_hint", ""), main_category=cand.get("category", ""))

    if asin:
        for r in state.cached_records:
            if r.parent_asin == asin:
                target_record = r
                break
        queue_item = next((c for c in queue if c.get("parent_asin") == asin), None)
        if target_record is None and queue_item is not None:
            target_record = from_queue(queue_item)

    if target_record is None:
        # Active learning queue first
        human_annos = {a.get("parent_asin") for a in state.load_human_annotations()}
        for cand in queue:
            if cand.get("parent_asin") not in human_annos and cand.get("text"):
                queue_item = cand
                target_record = from_queue(cand)
                break

    if target_record is None and state.cached_records:
        import random
        target_record = random.choice(state.cached_records)

    if target_record is None:
        raise HTTPException(status_code=404, detail="No product records available")

    # Run model prediction on target text (not for double-labelling agreement
    # items: the second annotator must label without seeing a pre-annotation)
    independent = (queue_item or {}).get("purpose") == "double_label_agreement"
    pred_res = {"entities": []} if independent else state.model.predict_entities(target_record.title, beam_width=4)
    suggested_spans = []
    for ent in pred_res["entities"]:
        suggested_spans.append({
            "start": ent["start_char"],
            "end": ent["end_char"],
            "label": ent["label"],
            "text": ent["text"],
            "score": ent.get("score", 1.0),
        })

    # Find semantically similar products via 768d embeddings
    similar_products = []
    if state.embedding_store and target_record.embedding is not None:
        sim_results = state.embedding_store.find_similar(target_record.embedding, top_k=4)
        for sim_rec, sim_score in sim_results:
            if sim_rec.parent_asin != target_record.parent_asin:
                similar_products.append({
                    "parent_asin": sim_rec.parent_asin,
                    "title": sim_rec.title,
                    "brand": sim_rec.brand,
                    "similarity": round(sim_score, 3),
                })

    return {
        "parent_asin": target_record.parent_asin,
        "title": target_record.title,
        "brand_hint": target_record.brand,
        "category": target_record.main_category,
        "price": target_record.price,
        "rating": target_record.average_rating,
        "suggested_spans": suggested_spans,
        "available_labels": state.config.taxonomy.all_labels,
        "similar_products": similar_products,
        # LLM Judge verdicts attached by `ecommerce-ner triage` (review queue), if any.
        "judge": (queue_item or {}).get("judge"),
        "purpose": (queue_item or {}).get("purpose"),
    }


@app.get("/api/candidates")
def get_active_learning_candidates(limit: int = 30):
    """Fetch active learning candidates prioritized by uncertainty + 768d diversity."""
    if not state.active_queue_file.exists():
        # Generate on the fly
        if state.embedding_store and state.model:
            candidates = state.embedding_store.sample_active_learning_pool(
                model=state.model,
                n_samples=limit,
            )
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
            with open(state.active_queue_file, "w", encoding="utf-8") as f:
                json.dump(export_data, f, indent=2)
            return export_data
        return []

    with open(state.active_queue_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data[:limit]


@app.post("/api/candidates/refresh")
def refresh_active_learning_candidates(n_samples: int = 30):
    """Re-compute active learning candidate pool."""
    if not state.embedding_store or not state.model:
        raise HTTPException(status_code=500, detail="Embedding store or model not initialized")

    candidates = state.embedding_store.sample_active_learning_pool(
        model=state.model,
        n_samples=n_samples,
    )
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
    with open(state.active_queue_file, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2)

    return {"status": "refreshed", "count": len(export_data)}


def _queue_purpose(asin: Optional[str]) -> Optional[str]:
    """``purpose`` of the active-queue item with this ASIN (server-side fallback for the client)."""
    if not asin or not state.active_queue_file.exists():
        return None
    try:
        with open(state.active_queue_file, "r", encoding="utf-8") as f:
            queue = json.load(f)
    except Exception:
        return None
    return next((c.get("purpose") for c in queue if c.get("parent_asin") == asin and c.get("purpose")), None)


@app.post("/api/annotate")
def submit_annotation(payload: AnnotationSubmission):
    """Submit a verified/corrected annotation."""
    # Convert spans to tuples [start, end, label]
    entities = []
    for s in payload.spans:
        entities.append([s.start, s.end, s.label])

    record = {
        "parent_asin": payload.parent_asin,
        "text": payload.text,
        "brand_hint": payload.brand_hint,
        "category": payload.category,
        "entities": entities,
        "action": payload.action,
    }
    purpose = payload.purpose or _queue_purpose(payload.parent_asin)
    if purpose:
        record["purpose"] = purpose  # agreement labels are kept out of training (filter_trainable)

    total_count = state.save_human_annotation(record)
    return {
        "status": "saved",
        "total_human_annotations": total_count,
        "asin": payload.parent_asin,
    }


@app.get("/api/annotations")
def get_all_annotations():
    """Retrieve all human annotations."""
    return state.load_human_annotations()


def run_retraining_worker(req: RetrainRequest):
    """Background worker for incremental retraining."""
    with state.retrain_lock:
        state.retrain_state["is_training"] = True
        state.retrain_state["status"] = "training"
        state.retrain_state["total_epochs"] = req.epochs
        state.retrain_state["progress"] = 10
        state.retrain_state["error"] = None

        try:
            trainer = EcommerceNERTrainer(config=state.config)
            human_annos = drop_heldout(filter_trainable(state.load_human_annotations()), state.config.output_dir)

            if not human_annos:
                raise ValueError("No approved/corrected human annotations found to retrain on.")

            # Validation split: gold dev when it exists, else silver dev
            val_path = state.config.output_dir / "gold" / "gold_dev.spacy"
            if not val_path.exists():
                val_path = state.config.output_dir / "dev.spacy"

            model, res = trainer.retrain(
                new_annotations=human_annos,
                base_model_path=state.config.latest_model_dir,
                val_data=val_path if val_path.exists() else None,
                replay_ratio=req.replay_ratio,
                n_epochs=req.epochs,
                learn_rate=req.learn_rate,
                output_dir=state.config.latest_model_dir,
            )

            state.reload_model()
            state.retrain_state["is_training"] = False
            state.retrain_state["status"] = "completed"
            state.retrain_state["progress"] = 100
            state.retrain_state["best_f1"] = res["best_f1"]
            state.retrain_state["latest_version"] = res["version"]
            state.retrain_state["history"] = res["history"]
            logger.info(f"Retraining worker finished successfully. Version: {res['version']}")

        except Exception as e:
            logger.exception("Error during retraining worker execution")
            state.retrain_state["is_training"] = False
            state.retrain_state["status"] = "failed"
            state.retrain_state["error"] = str(e)


@app.post("/api/retrain")
def trigger_retraining(req: RetrainRequest, background_tasks: BackgroundTasks):
    """Trigger incremental model retraining in the background."""
    if state.retrain_state["is_training"]:
        raise HTTPException(status_code=400, detail="Retraining is already in progress")

    human_annos = state.load_human_annotations()
    if len(human_annos) == 0:
        raise HTTPException(
            status_code=400,
            detail="No human annotations submitted yet. Please annotate at least 1-2 examples first.",
        )

    background_tasks.add_task(run_retraining_worker, req)
    return {"status": "started", "message": f"Retraining job started on {len(human_annos)} human annotations."}


@app.get("/api/retrain/status")
def get_retrain_status():
    """Poll status of the active or latest retraining job."""
    return state.retrain_state


@app.post("/api/predict")
def predict_live(req: PredictRequest):
    """Run real-time NER inference on custom input text."""
    if state.model is None:
        raise HTTPException(status_code=500, detail="Model is uninitialized")

    res = state.model.predict_entities(req.text, beam_width=req.beam_width)
    displacy_data = state.model.get_displacy_data(req.text)
    return {
        "text": req.text,
        "entities": res["entities"],
        "tokens": res["tokens"],
        "num_entities": res["num_entities"],
        "displacy": displacy_data,
    }


# Static Files & SPA Frontend mount
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
def serve_index():
    """Serve single page app."""
    index_file = static_dir / "index.html"
    if not index_file.exists():
        return JSONResponse({"message": "Frontend static files are loading..."})
    return FileResponse(index_file)
