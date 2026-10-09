# CODE GUIDE — E-Commerce spaCy NER Pipeline (read this first)

> Self-service orientation doc for AI agents. Read this file to get up to speed,
> then open only the specific modules you need. Last verified: 2026-10-09 (see "Repo state").

## 1. What this project is

A retrainable **spaCy NER pipeline for Amazon product titles** (88k rows in `products.csv`)
with 768-d dense product embeddings, an active-learning loop, and a FastAPI
human-in-the-loop annotation Studio.

- 5 entity labels: `BRAND`, `PRODUCT_TYPE`, `COMPATIBLE_DEVICE`, `MATERIAL`, `COLOR_ATTR`
- Silver-label bootstrapping from regex patterns + the CSV's `brand` metadata column
- Incremental retraining with an **exemplar replay buffer** (anti-catastrophic-forgetting)
- Active learning: 11 interchangeable query strategies (`al_strategies.AL_STRATEGIES`) —
  the original `hybrid`, `badge`, `margin`, `committee`, plus `random`, `uncertainty`,
  `uncertainty-cluster` (the AL guide's order / Zhdanov 2019), `badge-kmeanspp` (faithful
  BADGE), `coreset`, `neyman` (category-stratified budget), `ltr` (online LTR, top-k feedback)
- A comparison study (research plan, 26 Sep 2026): simulated-annotator harness on the LLM
  gold set, Level 1/2/3 runners + equal-budget tuning sweeps in `experiments/`, report
  generator. See `docs/STUDY.md`. An Oct 2026 adversarial audit (31 findings, all fixed)
  invalidated parts of the 30 Sep results; the **v2 sweeps are done** (report: `docs/STUDY_REPORT.md`).
- Judge-gated closed loop: calibrated confidence gate → LLM Judge → disagreement pool →
  human review, with a product Knowledge Graph (`triage.py`, `judge.py`, `kg.py`)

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
ecommerce-ner evaluate --detailed --model models/ner_gold   # gold test: macro/per-category/demand-wt F1
ecommerce-ner calibrate --model models/ner_gold [--calibrator features --gate-z 1.0]
                                           # confidence calibration + KG gate tau (Wilson lower bound)
ecommerce-ner score-pool --model models/ner_gold            # doubt scores for all 88k -> pool_scores.npz
ecommerce-ner simulate --strategy uncertainty-cluster       # one Level-2 harness run
ecommerce-ner experiment level1|level2|level3 [runner args] # study runners (experiments/*.py)
ecommerce-ner experiment level1-tune|level2-tune [args]     # equal-budget tuning sweeps -> tuned.json
ecommerce-ner triage --limit 500 [--llm-base-url URL] [--max-judge N]
                                           # gate -> Judge -> review queue + KG (N = Judge calls cap)
ecommerce-ner schedule --once                               # one scheduler tick (cron-able)
python experiments/make_report.py                           # -> docs/STUDY_RESULTS.md
```

Key data facts:
- `products.csv`: 88,046 rows, 722 MB. Columns: `parent_asin,title,brand,price,average_rating,rating_number,main_category,categories,features_text,description_text,embedding`. `\N` = null. `embedding` is a JSON-list-of-floats string, 768-dim, float32. **`features_text` and `description_text` are EMPTY in all 88,046 rows**, so `--text-field full` on the CSV adds nothing; full-text inputs come from the Amazon Reviews 2023 metadata (see §6 "Description text").
- `.gitignore` excludes `products.csv`, `models/`, `data_processed/`, `.venv/`, `*.egg-info/` — only code is versioned.
- `data_processed/` currently holds: `train/dev/test.spacy` (DocBins), `silver_annotations_{train,dev,test}.json`, `human_annotations.json` (Studio output), `sample_human_feedback.json` (demo), `active_learning_queue.json`.
  Study/Phase-4 data (see §8): `gold/`, `gold_ext/`, `gold_full/`, `gold_strat_work/`, `kg*/`, `letor/`,
  `pool_scores.npz`, `experiments/`.
- `models/` currently holds: `ner_latest` (silver baseline, live model), `ner_gold`, `ner_ext_gold`
  (6-label, TECH_SPEC) + versioned `ner_v_<YYYYMMDD_HHMMSS>` checkpoints.

## 3. Repo layout (module → what it does)

```
ecommerce_ner/
├── __init__.py        # Public exports (see __all__)
├── config.py          # EntityTaxonomy (5 labels), PipelineConfig (dataclass: paths,
│                      #   splits 80/10/10, seed=42, lr/epochs/patience, replay_ratio=0.8,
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
│                      #   (full 6-step cycle; steps 4-6 only if annotations provided);
│                      #   filter_trainable() (drops skipped + purpose=double_label_agreement),
│                      #   heldout_keys()/drop_heldout() (drop gold dev/test items from pools
│                      #   and retraining sets)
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

Study / closed-loop modules (added with the research plan):

```
ecommerce_ner/
├── uncertainty.py     # batched doubt scoring: predict_with_confidence (beam marginals, margin,
│                      #   entropy), greedy_action_probs (softmax prob of each greedy action; doubt
│                      #   uses it: score_texts(confidence="greedy") is the default, "beam" = old),
│                      #   DoubtFeatures (+ .vector() LTR features), doubt_score with
│                      #   missing-mandatory (BRAND/PRODUCT_TYPE) term, score_pool_csv (88k cache)
├── calibration.py     # ConfidenceCalibrator (isotonic|platt|per-label|"features" = span-feature
│                      #   GBM/logreg on span_features; CALIBRATOR_CHOICES, DEFAULT_CALIBRATOR=
│                      #   features), ECE/Brier, tune_threshold (tau for a target precision using
│                      #   the Wilson lower bound, DEFAULT_GATE_Z=1.0), gold_spans_for (token-snapped
│                      #   gold spans)
├── evaluation.py      # load_gold_split, evaluate_detailed (micro/macro/per-label/per-category F1,
│                      #   category F1 std, demand-weighted F1; primary F1 on token-snapped gold,
│                      #   plus raw_ents_p/r/f vs unsnapped gold and gold_snap_altered_frac)
├── strata.py          # build_strata, neyman_allocation, stratum_spreads, demand_score, prioritise
├── record_cache.py    # build/load_record_cache: ProductRecords + embeddings as .npz + .jsonl
├── simulation.py      # Level-2 harness: GoldOracle(gold, nlp=...) (simulated annotator; corrections
│                      #   counted vs token-snapped gold), GoldData (+ optional test_strat),
│                      #   SimulationConfig, run_simulation (learning curve JSON), start-model cache
│                      #   (fcntl lock + atomic rename + start_model.json marker)
├── closed_loop.py     # Level-3: run_closed_loop (A3 family + ablations; calibrator/gate_z/
│                      #   max_judge_per_round/requeue_deferred in its config, KG precision from
│                      #   item.ingested), SimulatedJudge (LEAKS gold, harness only), run_upper_bound
├── study_stats.py     # mean_ci, paired_wilcoxon, summarize/markdown_table, learning_curves
├── triage.py          # TriagePipeline (gate -> Judge -> disputed/auto/judge_agreed/deferred, KG
│                      #   ingest via kg_spans -> item.ingested, audit sample, max_judge cap with
│                      #   least-confident-first), select_review_batch (Neyman over the disagreement pool)
├── scheduler.py       # CycleScheduler + StoppingCriteria (cron --once or run_forever)
├── agreement.py       # span_agreement (span F1, token kappa), export_double_label_sample
├── online_ltr.py      # Chaudhuri & Tewari 2017: Alg. 1 (TopKFeedbackRanker), Alg. 2
│                      #   (ContextualTopKRanker, 4 surrogates), full-info baselines
├── ranking_bandits.py # Level-1 baselines: cascade UCB1/KL-UCB, PBM-UCB, TopRank, ranked Exp3,
│                      #   eps-greedy, CascadeLinUCB/TS, linear eps-greedy, DBGD, PDGD
├── ltr_envs.py        # E1-E4 environments, TopKFeedbackGuard (asserts top-k only), regret
│                      #   trackers, LETOR svmlight loader
├── llm_client.py      # LLMClient protocol, OpenAICompatibleClient (llama.cpp / hosted, usage + cost),
│                      #   MockLLMClient
├── llm_guidelines.py  # label definitions + few-shot loaded from scripts/llm_gold/annotate.py
├── judge.py           # LLMJudge (per-span verdicts correct|wrong_label|wrong_boundary|not_entity,
│                      #   missing entities), JudgeResult, judge_error_detection_metrics
├── synthetic.py       # SyntheticGenerator (rare-label titles; validation, dedupe, provenance)
├── kg.py              # KGNormalizer, extract_triples, KnowledgeGraph (JSONL / Neo4j CSV), audit CI
└── curation.py        # curate_training_set (dedupe, synthetic share cap, provenance)
experiments/level1_benchmark.py  # online LTR vs bandits (e1 | level1 [--tuned] | tune | grad-variance)
experiments/level2_samplers.py   # AL samplers x seeds x replay mix x budget (resumable; --tuned)
experiments/tune_level2.py       # Level-2 equal-budget tuning on seeds 100-102 -> level2/tuned.json
experiments/level3_systems.py    # A0-A3, A3-LTR, ablations, upper bound; --gate-study (calibrators)
experiments/phase4_eval.py       # Phase 4: TECH_SPEC (gold_ext, ner_ext_gold) + description text (gold_full)
experiments/train_transformer.py # roberta-base + ner (configs/transformer_ner.cfg), needs .venv-trf / cluster
experiments/foundation.py        # Phase-1 foundation numbers -> data_processed/experiments/foundation.json
experiments/make_report.py       # aggregates results -> docs/STUDY_RESULTS.md
scripts/llm_gold/                # gold labelling: annotate.py, gold_data.py (prepare | prepare-strat |
                                 #   finalize | strat-report), subset_tools.py (gold_ext/gold_full builders,
                                 #   add-descriptions), serve_llm*.sbatch (35B x4 GPUs, 9B x1 GPU)
scripts/cluster/                 # train_transformer.sbatch, study_cpu.sbatch (STUDY_CMD) -- see CLUSTER.md
docs/STUDY.md, docs/ANNOTATION_GUIDELINES.md, docs/STUDY_RESULTS.md (generated), CLUSTER.md
tests/test_study.py, test_online_ltr.py, test_ranking_bandits.py, test_llm_components.py, test_llm_gold.py,
      test_gate.py, test_strat_gold.py, test_phase4.py, test_transformer_config.py, test_tune_level2.py,
      test_level1_extra.py, test_audit_fixes{,_prod,_study}.py (regression tests of the Oct 2026 audit)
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

`ActiveLearningOrchestrator.run_cycle()` wraps the whole loop: sample (any `strategy`) →
(optionally) push to Studio → [if annotations given] convert to DocBin (approved/corrected
only) → pre-F1 → retrain (early stopping on gold dev) → post-F1 → **swap model only if F1
delta ≥ min_f1_improvement** on the gate set (default gold test, else silver test; per-label
F1 in `CycleResult`). With `strategy="ltr"` the annotations first update the LTR learner
(relevance = corrections to the previous queue). `CycleScheduler` runs cycles on a schedule.

Closed loop (`ecommerce-ner triage`): NER + calibrated confidence → spans ≥ tau go straight
to the KG (route auto) → the rest go to the LLM Judge → Judge agrees: KG (route judge,
judge_verified) / disagrees: review queue (Studio queue JSON with a `judge` field; the
Studio shows the verdict and can apply its fixes).

## 5. Web Studio API (web/app.py)

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | SPA (static/index.html) |
| `/api/stats` | GET | dataset/annotation counts, label counts, model version, val_f1, retrain status |
| `/api/sample/next` | GET | next record (optional `?asin=`; falls back to active queue, then random); returns suggested_spans + similar_products (768-d) + `judge` (queue item's Judge verdicts, if any). Queue items not in the 1500 cached records are served from the queue row itself; `purpose=double_label_agreement` items get no suggested spans |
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
- **Studio retrain** trains on the ENTIRE `human_annotations.json` (not just new ones) each run,
  after `filter_trainable` + `drop_heldout`. The Studio persists `purpose` on saved annotations;
  `purpose=double_label_agreement` items (and gold dev/test ASINs/texts) are never trained on.
  CLI `retrain` applies the same filters and early-stops on `gold_dev.spacy` when it exists.
  `agreement-sample` now samples gold **train** by default (dev/test gate model selection).
- `AmazonProductsLoader.__init__` raises FileNotFoundError if the CSV is missing — web app
  startup assumes `products.csv` at CWD.
- The CSV is only ever read via streaming or `load_batch`; don't `pd.read_csv` the whole file
  with embeddings (722 MB). Experiments read `data_processed/gold/gold_records.{npz,jsonl}`
  (`ecommerce-ner cache-records --gold`) instead.
- **Three confidence definitions**: `EcommerceNERModel.predict_entities` gives spans missing
  from the beam score 1.0 (legacy, used by hybrid/Studio); `uncertainty.predict_with_confidence`
  gives them 0.0 (beam marginal, the `score` field) — calibrators are fitted on that, don't mix
  them. Since the Oct audit, **doubt scoring** (`score_texts`, samplers, `score-pool`) defaults to
  `confidence="greedy"`: the product of the greedy actions' softmax probabilities
  (`uncertainty.greedy_action_probs`) for the emitted entity, because the beam marginal missed
  entities the greedy parse emits. `confidence="beam"` restores the old doubt. `pool_scores.npz`
  written before the audit used beam doubt; re-run `score-pool` to refresh it.
- **Calibrators**: `isotonic | per-label | features` (`calibration.CALIBRATOR_CHOICES`; default
  for the closed loop is `features`, a GBM on span features that separates spans the 1-D beam
  score cannot; the only one that reaches 0.9 precision with ~100-label start models).
  `tune_threshold` picks tau so the **Wilson lower bound** (`gate_z` SEs, default 1.0; 0 = point
  estimate) of held-out precision reaches the target. `models/ner_gold/calibration.json` is the
  older isotonic fit (30 Sep).
- **Gold F1 ≠ silver F1**: the silver-trained `ner_latest` scores 0.94 on silver test but
  ~0.56 on gold test. Evaluate on `data_processed/gold/gold_test.*` (`evaluate --detailed`).
- **Snapped vs raw gold**: the primary F1 (`ents_f`) scores against gold snapped to the model's
  tokens (`calibration.gold_spans_for`), because ~9% of LLM gold spans start/end inside a token.
  `evaluate_detailed` also reports `raw_ents_p/r/f` vs the unsnapped gold and
  `gold_snap_altered_frac` (`ner_gold` on gold test: 0.8428 primary, 0.7818 raw, 9.1% of gold spans
  altered). `GoldOracle(gold, nlp=model.nlp)` counts corrections against the same snapped spans
  (it used to count against unsnapped gold, charging items for boundaries no model can produce).
- **`gold_test_strat`**: 600 records, 15 categories x 40, disjoint from every gold split
  (`gold_data.py prepare-strat | finalize --only-split test_strat | strat-report`). `GoldData`
  loads it if present and runs report F1 under `"test_strat"` next to `"test"`; it is for the
  across-category variance metrics. Never sampled.
- **`replay_ratio` default is 0.8 everywhere** (PipelineConfig, SimulationConfig, CLI, Studio,
  runners) = old share of each retrain mix = 20/80 new/old (Level-2 finding of 30 Sep, which
  was run before the audit). `retrain` computes `n_replay = n_new * r/(1-min(r,0.9))`.
- `retrain()` replay default is now `data_processed/gold/gold_train.json` if it exists (else
  silver). `annotations_to_docbin` drops `skipped` items (pass `actions=None` to keep all; the
  gold finalizer does). The Studio retrain filters the same way and validates on gold dev.
- **LTR pool sampler uses delayed feedback**: a batch of B = ceil(B/k) LTR rounds ranked with
  the same w; `feedback()` replays them via the ranker's private `_pending`/`t`. Pending
  rounds are serialized in the state JSON (`data_processed/ltr_state.json`).
  **Audit bug (fixed)**: the replay used the stale scores recorded at play time for every one of
  the ceil(B/k) steps, so w overshot and flipped sign every AL round. The gradient is now taken
  at the CURRENT w (sigma / sigma_det / gamma stay as played for the importance weights). The
  30 Sep finding "LTR tied with random, w barely moves" is therefore **invalid**; re-run.
- **TriagePipeline.kg_spans** decides what enters the KG, by route (`item.ingested`; the
  closed loop measures KG precision from exactly that). Audit fixes: the no-bypass ablation
  used to auto-ingest anyway, and confident spans the Judge flagged were ingested. Now:
  no-bypass ingests only judge-agreed records (route `judge`), flagged confident spans are
  held back. `max_judge` caps Judge calls per run (least-confident first); the overflow is route
  `deferred` (neither judged nor ingested; `requeue_deferred` puts it at the tail of the queue).
- **SimulatedJudge leaks gold** by construction (harness / what-if only). Real A3 results need
  `--llm-base-url`; results carry `judge_kind`.
- **Start-model cache** (`simulation`, `experiments/.../start_models/`): built under an
  `fcntl` lock, written to a temp dir and renamed atomically, with a `start_model.json` marker.
  Legacy caches without the marker are reused as finished.
- **Runner resume**: Level 2/3 skip an existing run file only if its stored config equals the
  requested protocol (else `ProtocolMismatch`, use a new `--tag`); Level 2 also records
  `code_version` (hash of `ecommerce_ner/**/*.py`) and warns on mixed code. A differing earlier
  `protocol.json` is kept as `protocol_<timestamp>.json`.
- **Level 1 audit fixes**: `alg2_svm` on 1-document queries gives a zero gradient (no top-2 pair), and
  `alg2_kl` runs in the log domain (no NaN/overflow); `--letor-normalize` defaults to
  `query` (per-query min-max; needed for raw MSLR features), results record
  `feedback_used_per_round` (what the estimator reads: 1, or 2 for svm) next to the revealed k.
  `zt_nw2` (Zhang & Tewari 2023, P@n) is a faithful implementation: at m=20, n=5 the theory
  gamma = eta*K*V clips to 1, i.e. it plays uniformly. Run it at m=6, n=2
  (`--m 6 --precision-n 2 --horizon 20000 --k 1`); the v2 run.sh does.
- **Description text**: `products.csv` `features_text`/`description_text` are empty in all
  88,046 rows. Phase-4 full-text inputs (`title | features | description`) were built from the
  Amazon Reviews 2023 metadata (`meta_Cell_Phones_and_Accessories.jsonl`; all 2,499 `gold_ext`
  ids found; the CSV is an ordered subsequence of that file) with
  `subset_tools.py filter-meta` + `add-descriptions` -> `data_processed/gold_full/`.
- **LLM servers**: gold = Qwen3.6-35B-A3B on 4 GPUs (`serve_llm.sbatch`). Since 9 Oct the Judge,
  synthetic generator and Phase-4 full-text gold use **Qwen3.5-9B UD-Q5_K_XL on ONE 2080 Ti**
  (`serve_llm_1gpu.sbatch`, alias `qwen3.5-9b`, `PORT` env for a second instance; Judge on
  :8090, annotation on :8091 via ssh tunnels; model pushed with `sbcast`, see CLUSTER.md).
  ~1.06 rec/s warm on titles; mention F1 0.80 vs the 35B title gold (35B self-agreement 0.92).
  Upside: the Judge is a different model from the gold annotator. Caveat: full-text gold comes
  from the weaker 9B annotator; a 9B re-annotation of the title test set is planned as a
  same-annotator control. `--llm-model` defaults to `qwen3.6-35b-a3b`; pass `qwen3.5-9b`.
- Study runners set OMP/BLAS threads to 1 per worker — parallelism is across runs. With 5
  seeds a paired two-sided Wilcoxon can never reach p < 0.05 (min 0.0625); defaults use 6.
- `EntityTaxonomy(extended=True)` adds TECH_SPEC; default models/gold stay 5-label.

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
- **LLM gold data** in `data_processed/gold/` (built by `scripts/llm_gold/`, see its
  docstrings): `gold_{train,dev,test}.{json,spacy}` = 6195/499/500 records, Studio
  annotation schema + `llm_agreement`, `needs_review`, `source` (silver|random).
  Every silver ASIN keeps its silver split, so `gold_test` re-annotates the silver
  test set. Labelled by Qwen3.6-35B-A3B on ada (two passes; pass A kept, pass
  disagreement -> `needs_review`). `gold_report.json` has stats + silver-vs-gold F1
  (silver micro-F1 ≈ 0.55 vs gold: P 0.80 / R 0.42). ~8% of gold spans sit inside
  one en_core_web_sm token (e.g. `14/13/12`) and are expanded in the .spacy files.
- Model versions on disk: 4× `ner_v_20260819_*` + `ner_latest` (silver baseline from demo run:
  0.94 F1 on silver test but **0.557 on gold test**) + **`ner_gold`** (trained on all of
  gold_train, 15 epochs: gold-test F1 0.843, macro 0.862; `calibration.json` next to it —
  ECE 0.173 → 0.015, KG gate tau 0.74 for 0.90 precision, 80% of entities pass).
  `ner_latest` was deliberately left as-is; promote `ner_gold` by copying it over if wanted.
- Research-plan implementation (Sep-Oct 2026, uncommitted at time of writing): see
  `docs/STUDY.md` (roadmap → code, protocol, decisions, limitations) and `docs/STUDY_RESULTS.md`
  (generated tables; regenerate with `experiments/make_report.py` once the v2 sweeps finish).
  Other artifacts in `data_processed/`: `gold/gold_records.{npz,jsonl}` (record cache),
  `gold/gold_test_strat.*` (600 records), `pool_scores.npz` (all 88,045 titles scored by
  ner_gold; beam-doubt, pre-audit), `kg_gold/` (KG from gold_train: 58,850 edges), `kg/` +
  `review_queue.json` (triage demo), `gold_ext/` (TECH_SPEC gold: dev/test + 1,500-title train
  subset; `models/ner_ext_gold`), `gold_full/` (title+features+description inputs from the
  Amazon Reviews 2023 metadata; 9B annotation of 2,499 ids still running, raw pass A only),
  `letor/` (MQ2007/MQ2008), `experiments/{level1,level2,level3,start_models,gate,phase4,
  transformer}/`, `experiments/foundation.json`.
- **Oct 2026 adversarial audit**: 31 confirmed findings, all fixed, each with a regression test
  in `tests/test_audit_fixes.py`, `test_audit_fixes_prod.py`, `test_audit_fixes_study.py`,
  `test_level1_extra.py`. The ones that change results: OnlineLTRSampler stale-score feedback
  replay (30 Sep LTR conclusion invalid), GoldOracle corrections vs unsnapped gold, TriagePipeline
  KG ingestion (no-bypass ablation, flagged spans), greedy-action doubt scoring, agreement-sample
  / `purpose` / held-out gold leakage into retraining, start-model cache races, runner resume
  checks, replay default 0.25 -> 0.8, Level-1 estimator fixes (see §6). **All 30 Sep findings
  in docs/STUDY.md that touch these are marked superseded.**
- **v2 sweeps (done 9 Oct 2026; see docs/STUDY_REPORT.md)** — all at replay 0.8, calibrator `features`, gate_z 1:
  `experiments/level1_v2/` (tuned, level1, level1_nw2_m6, e1, grad_variance; `run.sh`),
  `experiments/level2_v2/` (tuning tag `tune-v2` -> `tuned.json`; eval tag `tuned-v2`, 20 seeds,
  run on the cluster), `experiments/level3_v2/` (`sim-v2`: all arms, A1 sampler `badge-kmeanspp`;
  `llm-v2`: A3, A3-LTR, A3-no-synthetic with the 9B Judge, max 150 Judge calls/round).
  Headlines: Level 2 (20 seeds) only BADGE / margin beat random (+0.003..+0.006 AUC), doubt-driven samplers lose,
  online LTR (11/20 seeds, cluster run stopped) is below random; Level 3 sim-v2: A3 ~ A1 ~ random on F1, ~-0.01 strat category
  F1 std; **`llm-v2` (real 9B Judge) is INVALID beyond rounds 1-2** (network outage 9 Oct ~05:00-05:30: Judge calls all failed from
  round 5, partly rounds 3-4; re-run with the abort-on-Judge-failure guard); transformer backbone not run. Regenerate tables:
  `python experiments/make_report.py --level1-dir data_processed/experiments/level1_v2 --level2-tags tuned-v2 --level3-tags sim-v2 llm-v2
  [--tag-note TAG TEXT]` -> docs/STUDY_RESULTS.md.
- Tests: `pytest -q tests/ -p no:cacheprovider` — 208 passed, 1 skipped (~2 min, 16 files:
  test_pipeline, test_web, test_study, test_online_ltr, test_ranking_bandits,
  test_llm_components, test_llm_gold, test_gate, test_strat_gold, test_phase4,
  test_transformer_config, test_tune_level2, test_level1_extra, test_audit_fixes{,_prod,_study}).

## 9. Conventions

- Type hints + dataclasses throughout; Rich for CLI output; `logging` in library code.
- New CLI commands: add `cmd_*` in `cli.py` + subparser in `main()`.
- Study runners live in `experiments/` (scripts, not a package): one JSON per (arm, seed),
  resumable, results under `data_processed/experiments/` (gitignored). `ecommerce-ner
  experiment <level1|level1-tune|level2|level2-tune|level3>` forwards to them. Tuning is
  equal-budget (same G configs per arm, config 0 = default, separate seeds, never gold test).
- Cluster work (ada): read CLUSTER.md first; code + gold data go to `/home2/$USER/pipeline`.
- Tests use plain pytest (no markers), `tmp_path` for artifacts, mock random 768-d embeddings —
  tests never touch `products.csv`.
- Adding entity labels: update `EntityTaxonomy` in `config.py` AND pattern banks in
  `bootstrapper.py` (see docs/MODEL_EXTENSION_GUIDE.md §3).
