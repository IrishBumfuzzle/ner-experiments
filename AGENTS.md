# CODE GUIDE — E-Commerce spaCy NER Pipeline (read this first)

> Self-service orientation doc for AI agents. Read this file to get up to speed,
> then open only the specific modules you need. Last verified: 2026-07 (see "Repo state").

## 1. What this project is

A retrainable **spaCy NER pipeline for Amazon product titles** (88k rows in `products.csv`)
with 768-d dense product embeddings, an active-learning loop, and a FastAPI
human-in-the-loop annotation Studio.

- 5 entity labels: `BRAND`, `PRODUCT_TYPE`, `COMPATIBLE_DEVICE`, `MATERIAL`, `COLOR_ATTR`
- Silver-label bootstrapping from regex patterns + the CSV's `brand` metadata column
- Incremental retraining with an **exemplar replay buffer** (anti-catastrophic-forgetting)
- Active learning: 4 interchangeable query strategies — `hybrid` (uncertainty × 768d
  embedding diversity, the original), `badge` (BADGE diverse gradient embeddings),
  `margin` (beam-parse top-1/top-2 gap), `committee` (2-model entity disagreement)

## 2. Environment & quick commands

```bash
cd /home/irishbumfuzzle/Coding/res/pipeline
source .venv/bin/activate            # Python 3.12, spaCy 3.8.15, en_core_web_sm installed
pytest -v tests/                     # test_pipeline.py + test_web.py (all pass as of last check)
ecommerce-ner --help                 # CLI entry point (pyproject [project.scripts])
python examples/demo_pipeline.py     # end-to-end demo (trains a small model, ~minutes)
ecommerce-ner studio --port 8000     # Web Studio → http://127.0.0.1:8000
python examples/compare_al_strategies.py --pool-size 400 --n-samples 20
                                           # side-by-side hybrid/badge/margin/committee comparison
```

Key data facts:
- `products.csv`: 88,046 rows, 722 MB. Columns: `parent_asin,title,brand,price,average_rating,rating_number,main_category,categories,features_text,description_text,embedding`. `\N` = null. `embedding` is a JSON-list-of-floats string, 768-dim, float32.
- `.gitignore` excludes `products.csv`, `models/`, `data_processed/`, `.venv/`, `*.egg-info/` — only code is versioned.
- `data_processed/` currently holds: `train/dev/test.spacy` (DocBins), `silver_annotations_{train,dev,test}.json`, `human_annotations.json` (Studio output), `sample_human_feedback.json` (demo), `active_learning_queue.json`.
- `models/` currently holds: `ner_latest` (live model) + versioned `ner_v_<YYYYMMDD_HHMMSS>` checkpoints.

## 3. Repo layout (module → what it does)

```
ecommerce_ner/
├── __init__.py        # Public exports (see __all__)
├── config.py          # EntityTaxonomy (5 labels), PipelineConfig (dataclass: paths,
│                      #   splits 80/10/10, seed=42, lr/epochs/patience, replay_ratio=0.25,
│                      #   retrain lr=5e-4, embedding_dim=768, ensure_directories())
├── data_loader.py     # ProductRecord dataclass (+full_text prop); AmazonProductsLoader:
│                      #   stream_records() (row-by-row csv, min_title_len=5), load_batch(),
│                      #   load_dataframe(); parse_embedding/float/int/categories helpers
├── bootstrapper.py    # SilverAnnotationBootstrapper: regex pattern banks (known brands,
│                      #   device regex, product types, materials, colors) + brand column
│                      #   hint; overlap resolution by (length desc, priority desc, start);
│                      #   generate_silver_dataset() → train/dev/test .spacy + raw JSON
├── model.py           # EcommerceNERModel wraps spacy Language: create_blank/create_from_base/
│                      #   load/save (writes ner_metadata.json); predict_entities() with
│                      #   beam_parse confidence estimate (heuristic, clamped 0..1);
│                      #   predict_batch() (nlp.pipe); get_displacy_data()
├── trainer.py         # EcommerceNERTrainer: _prepare_examples (accepts .spacy path,
│                      #   .json path, DocBin, List[dict]); evaluate() (spaCy Scorer);
│                      #   train() (compounding minibatches, early stopping w/ patience,
│                      #   saves best val checkpoint); retrain() (fine-tune from checkpoint,
│                      #   exemplar replay sampling, versioned dir ner_v_<ts>)
├── embeddings.py      # EmbeddingStore: L2-normalized 768-d matrix; find_similar() (dot),
│                      #   sample_diversity() (MiniBatchKMeans, picks nearest-to-centroid per
│                      #   cluster), calculate_uncertainty() (0.6*coverage_gap +
│                      #   0.4*low_confidence; 0.95 if zero entities),
│                      #   sample_active_learning_pool() (3x pool → uncertainty ×
│                      #   diversity, weights 0.6/0.4, top-N) → ActiveLearningCandidate list
├── inference.py       # EcommercePredictor: extract_entities / predict_product /
│                      #   predict_batch / format_for_web_annotator (Label-Studio-ish schema)
├── active_learning.py # annotations_to_docbin() (JSON→.spacy, step 4),
│                      #   push_candidates_to_studio() (POST /api/candidates/refresh),
│                      #   CycleResult dataclass, ActiveLearningOrchestrator.run_cycle()
│                      #   (full 6-step cycle; steps 4-6 only if annotations provided)
├── al_strategies.py   # Query strategies behind sample-active --strategy:
│                      #   sample_candidates() dispatcher + AL_STRATEGIES registry;
│                      #   BadgeSampler (NER gradient embeddings w.r.t. the final scoring
│                      #     matrix, pseudo-label = model's own prediction, K-Means k=batch,
│                      #     farthest-from-centroid per cluster), MarginSampler (beam top-1/-2
│                      #     gap), CommitteeSampler (1 − entity F1 between two checkpoints),
│                      #   hybrid = the original EmbeddingStore path. All return
│                      #   ActiveLearningCandidate lists → queue JSON / Studio work unchanged.
├── cli.py             # argparse subcommands, Rich output: bootstrap, train, retrain,
│                      #   evaluate, predict, sample-active (--strategy hybrid|badge|margin|
│                      #   committee, --model-b, --beam-width, --random-state),
│                      #   convert-annotations, run-cycle, studio (+ web alias)
└── web/
    ├── app.py         # FastAPI Studio. Global `state = StudioState()`: caches 1500 records
    │                  #   w/ embeddings at startup, loads ner_latest, thread locks,
    │                  #   atomic annotation writes (tmp + os.replace), BackgroundTasks
    │                  #   retrain worker with retrain_state dict
    └── static/        # SPA: index.html + js/app.js (drag-highlight, hotkeys, queue tab,
                       #   playground, retrain polling) + css/style.css
examples/demo_pipeline.py   # 7-step demo: load → bootstrap → train → eval → predict → AL sample → retrain
tests/test_pipeline.py      # 16 tests incl. bootstrapper overlap/brand cleaning, beam
                            #   confidence, annotations_to_docbin, orchestrator cycle
                            #   (pending + full + swap logic), and the 4 AL strategies
                            #   (badge determinism + weight invariance, margin, committee,
                            #   dispatch); tmp_path fixtures, mock embeddings
tests/test_web.py           # 7 FastAPI TestClient tests (stats, sample, annotate,
                            #   predict, candidates, index)
docs/MODEL_EXTENSION_GUIDE.md  # How to upgrade base model, add labels, HF transformers,
                               #   textcat head, swap embedding model (sent-transformers/BGE)
```

## 4. The lifecycle (how pieces connect)

```
products.csv ──AmazonProductsLoader.stream_records──▶ ProductRecord (title, brand, 768-d emb)
        │
        ├─[bootstrap] SilverAnnotationBootstrapper (regex + brand hint)
        │     → data_processed/{train,dev,test}.spacy + silver_annotations_*.json
        │
        ├─[train] EcommerceNERTrainer.train → models/ner_latest
        │
        ├─[AL sample] sample_candidates(strategy, ...) — hybrid|badge|margin|committee
        │     → data_processed/active_learning_queue.json
        │     (compare: examples/compare_al_strategies.py → data_processed/al_queues/<name>.json)
        │
        ├─[annotate] Human labels via Studio (web) → data_processed/human_annotations.json
        │     (schema: {parent_asin, text, brand_hint, category, entities:[[s,e,label]...], action, timestamp})
        │
        └─[retrain] EcommerceNERTrainer.retrain
              - fine-tunes from checkpoint (default models/ner_latest)
              - replay: n_replay = int(len(new) * ratio/(1-min(ratio,0.9))) sampled from
                historical data (default: data_processed/silver_annotations_train.json)
              - saves models/ner_v_<ts>/ (and models/ner_latest/ if output_dir given)
```

`ActiveLearningOrchestrator.run_cycle()` wraps the whole loop: sample → (optionally) push to
Studio → [if annotations given] convert to DocBin → pre-F1 → retrain → post-F1 → **swap
model only if F1 delta ≥ min_f1_improvement** (saves retrained model over the live path).

## 5. Web Studio API (web/app.py)

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | SPA (static/index.html) |
| `/api/stats` | GET | dataset/annotation counts, label counts, model version, val_f1, retrain status |
| `/api/sample/next` | GET | next record (optional `?asin=`; falls back to active queue, then random); returns suggested_spans + similar_products (768-d) |
| `/api/annotate` | POST | save/update annotation (dedup by asin or text); atomic write |
| `/api/annotations` | GET | all human annotations |
| `/api/candidates` | GET | active queue (generates on the fly if missing) |
| `/api/candidates/refresh` | POST | recompute queue (this is what `push_candidates_to_studio` hits) |
| `/api/retrain` | POST | background retrain on human_annotations.json (`RetrainRequest: epochs, replay_ratio, learn_rate`) |
| `/api/retrain/status` | GET | poll `retrain_state` |
| `/api/predict` | POST | live inference + displaCy payload (`PredictRequest: text, beam_width`) |

## 6. Gotchas & implementation details

- **Confidence scores are a heuristic**: `predict_entities` runs `ner.beam_parse` and sums beam
  parse scores per span, then clamps to [0,1]; spans missing from beams default to 1.0.
  `predict_batch` (no beam) hard-codes 1.0. Don't treat scores as calibrated probabilities.
- **Span alignment**: everywhere (bootstrapper, trainer, docbin converter) the pattern is
  `doc.char_span(..., alignment_mode="contract")` with fallback `"expand"`, then
  `spacy.util.filter_spans`.
- **Overlap resolution in bootstrapper**: sort by (span length desc, priority desc, start asc);
  priority: brand-hint 10 > known brand 9 > device 8 > product type 7 > material 6 > color 5.
  Multi-word patterns are ordered longest-first inside each regex.
- **Trainer saves best checkpoint INSIDE the epoch loop** (when val F1 improves), but the
  `model.save()` calls are deliberately made **outside** `nlp.select_pipes` so all pipes stay
  enabled in the saved config. After training it reloads the best checkpoint from disk.
- **`retrain()` default behavior**: `historical_data=None` → auto-picks
  `data_processed/silver_annotations_train.json` if it exists. `output_dir=None` → only the
  versioned dir is written (NOT ner_latest). CLI `retrain` defaults `--output models/ner_latest`
  so it also refreshes latest; the Web Studio passes `output_dir=latest`.
- **Early stopping** uses `patience` (4) counting epochs without val-F1 improvement.
  Without a val set, "val F1" is faked as `1/(1+loss)`.
- **Active learning diversity**: `MiniBatchKMeans(n_clusters=n_samples)` then picks the member
  closest to each centroid; final diversity score = 1 − cosine(record, global centroid) of the
  whole store. Pre-filter pool is `min(3*n_samples, len)`.
- **thinc 8.3 gradient API traps** (bit me in al_strategies.py — read before touching grads):
  - `Model.get_gradients()` maps param id → **(param, grad) TUPLE**. Use `node.get_grad(name)`
    for the grad array; `np.asarray(tuple)` silently stacks weights+grad into a (2,…) array.
  - Gradients are only cleared as a side effect of `finish_update(sgd)` (the optimizer does
    `gradient *= 0` in-place). Do forward+backward without finish_update and grads
    ACCUMULATE across calls via `inc_grad` — zero them first (`_clear_grads` in
    al_strategies.py).
  - spaCy 3.8 `ParserStepModel` (created by `ner.model.begin_update(docs)`) carries a
    hard-coded 0.1 state-vector dropout applied whenever `is_train=True`, regardless of the
    pipeline drop config. al_strategies disables it per-stepwise
    (`stepwise.attrs["dropout_rate"] = 0.0`) so gradient embeddings are deterministic.
    `predict`/beam parse (is_train=False) are unaffected, which is why normal predictions
    are deterministic.
- **Studio startup side effects**: `StudioState.__init__` runs at import time of `web.app`
  (loads 1500 records + model). `/api/stats` has a hardcoded fallback `val_f1=0.9478` and
  `total_dataset_records=88046`.
- **Studio retrain** trains on the ENTIRE `human_annotations.json` (not just new ones) each run.
- `AmazonProductsLoader.__init__` raises FileNotFoundError if the CSV is missing — web app
  startup assumes `products.csv` at CWD.
- The CSV is only ever read via streaming or `load_batch`; don't `pd.read_csv` the whole file
  with embeddings (722 MB).

## 7. JSON schemas (quick reference)

- **Annotation item** (human feedback / Studio):
  `{"text": str, "entities": [[start_char, end_char, label], ...]}` — Studio adds
  `parent_asin, brand_hint, category, action (approved|corrected|skipped), timestamp`.
  `entities` also accepts `{"start","end","label"}` dicts in most converters.
- **Active queue item** (`active_learning_queue.json`):
  `{parent_asin, text, brand_hint, category, uncertainty_score, diversity_score,
  combined_priority, model_predictions:[{text,label,start_char,end_char,...}]}`
- **ner_metadata.json** (in each model dir): `{labels, pipe_names, metadata:{...}}` where
  metadata carries version/val_f1/epoch/history etc.
- **CycleResult**: `cycle_number, version, new_samples, total_training_samples,
  pre/post_retrain_f1, f1_delta, model_swapped, queue_path, docbin_path, history`.

## 8. Repo state (as of this doc)

- Git history on `main` (no remote): initial pipeline → Web Studio → 6-step active-learning
  orchestrator (CLI + Studio integration) → bugfixes (Studio startup crash, span-removal
  index, DocBin tokenizer mismatch) → AGENTS.md → AL strategy comparison (al_strategies.py,
  `--strategy` CLI flags, examples/compare_al_strategies.py, 4 strategy tests).
- `data_processed/` additionally holds `al_queues/{hybrid|badge|margin|committee}.json`
  (per-strategy sample queues from the comparison script).
- Model versions on disk: 4× `ner_v_20260819_*` + `ner_latest` (baseline from demo run).
- 22 tests, all passing.

## 9. Conventions

- Type hints + dataclasses throughout; Rich for CLI output; `logging` in library code.
- New CLI commands: add `cmd_*` in `cli.py` + subparser in `main()`.
- Tests use plain pytest (no markers), `tmp_path` for artifacts, mock random 768-d embeddings —
  tests never touch `products.csv`.
- Adding entity labels: update `EntityTaxonomy` in `config.py` AND pattern banks in
  `bootstrapper.py` (see docs/MODEL_EXTENSION_GUIDE.md §3).
