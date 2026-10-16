# BADGE vs random at scale: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything needed to run the BADGE-vs-random comparison at 50k to 100k labels on the spaCy CNN and roberta-base backbones: data fetch/split, 9B labelling driver, batched GPU BADGE, study runner, timing mode, report, cluster scripts.

**Architecture:** New library modules (`scale_data`, `scale_labels`, `badge_fast`, `scale_study`) hold all logic and are unit-tested with mock data. Thin scripts in `experiments/` (`scale_prep.py`, `badge_scale.py`, `badge_scale_report.py`) and a stdlib-only labelling driver in `scripts/llm_gold/` are wired to the CLI through the existing `ecommerce-ner experiment <name>` forwarder. Runs are one JSON per (backbone, batch, sampler, seed), checkpointed after every round, resumable, with a stored config and `ProtocolMismatch`.

**Tech Stack:** Python 3.12, spaCy 3.8.15 / thinc 8.3, torch (GPU picking, CPU fallback), spacy-transformers (`.venv-trf`), scipy (Wilcoxon via `study_stats`), pytest, Slurm on ada.

**Spec:** `docs/superpowers/specs/2026-10-16-badge-vs-random-at-scale-design.md`

## Global Constraints

- Domain Cell Phones & Accessories only; the existing 5 labels (BRAND, PRODUCT_TYPE, COMPATIBLE_DEVICE, MATERIAL, COLOR_ATTR); no new labels, no other categories downloaded.
- One annotator for everything in the study: Qwen3.5-9B (`annotator: qwen3.5-9b` plus prompt version on every row). The 35B gold is a secondary check only, never in training or the primary test set.
- BADGE runs exactly: Ash et al. 2020 k-means++ seeding on the full gradient embeddings, no random projection, no pool pre-filtering (spaCy). Both backbones: exact gradient embeddings, see D3.
- Pairing: BADGE and random of one seed share base set, base model, test set, dev set, training recipe, annotator.
- Retrain from scratch every round (blank `en` + fresh 5-label NER for spaCy), same epochs / lr / early stopping for both samplers, recorded in the run config.
- Total budget: every run grows 50k to 100k labels: batch 10k = 5 rounds, 5k = 10 rounds, 1k = 50 rounds.
- Test: stratified by sub-category, 500 per stratum; dev: random 5k; both carved out after dedupe and before the pool; pool = ~400k new + existing 88k minus test/dev; all disjoint including exact normalised title text.
- Sub-category = second level of the raw `categories` path; no path = `uncategorised`; too-rare second-level values merged into `other`; `main_category` recorded but never stratified on.
- Labelling fails loudly: abort on repeated server errors, unparseable responses are failures (never zero entities), append-only and resumable, failure count reported and ~0 before the study starts.
- Seeds: spaCy 20; transformer 6-10 (never below 6 per cell); each seed draws its own random 50k base set.
- Loss definitions: test loss = NER oracle loss (the value spaCy reports as `losses["ner"]`), eval mode, per title, on the fixed test set; train loss = same loss on the current labelled set after training, eval mode.
- Tests use `tmp_path` and mock data, never `products.csv` or the network.
- No git commits/branches/pushes; no ssh to the cluster; existing `models/` and `data_processed/` artifacts untouched, new outputs under `data_processed/scale/`.

## Decisions left to the builder (recorded here)

- **D1 Layout.** New modules + new runner scripts instead of extending `simulation.py` (its oracle/pool model is gold-JSON based and its recipe is fine-tune/replay).
- **D2 Recipes.** spaCy: `EcommerceNERTrainer.train` on a blank `en` + fresh NER, batch size 128 (compounding from 4), dropout 0.2, lr 0.001, up to 10 epochs, patience 2 on 5k-dev F1, best-dev checkpoint. Transformer: `configs/transformer_ner.cfg` with `max_steps = ceil(3 epochs x n_train / 50)` (about 50 titles per padded batch), `eval_frequency = max(100, max_steps // 10)`, `patience = 3 x eval_frequency`, warmup 200, seed per run. All are runner arguments stored in the run config.
- **D3 Transformer BADGE layer.** The config has `use_upper = false`, so `ner.model.layers[-1]` is a `noop`, not a scoring layer. The final scoring layer is the transition model's `lower` PrecomputableAffine (`scores = maxout_p(sum_f W[f] . x_{token_f} + b)`, nF = 3 state-token slots, nP = 2, x = the head's own Linear(768 -> hidden_width = 64) output). Embedding of a title = exact gradient of the pseudo-label loss w.r.t. `W` (nF x nO x nP x 64 = 8,064 dims for 5 labels) summed over decoding steps; a padded slot (id -1) contributes nothing. Reading the spaCy source showed the width is 64, not 768 (the plan first assumed about 48k dims and a random projection): the exact embedding of 440k titles is 7.1 GB in float16, which fits an 11 GB 2080 Ti, so **no random projection is used** and the "exact BADGE" rule holds for both backbones. (spaCy CNN: the `upper` Linear, nO x 64 = 1,344 dims, float32 2.4 GB.)
- **D4 Seeds / sampler randomness.** Base set: `default_rng(seed)` permutation of the pool. Round r picks use `seed * 1000 + r` for both samplers.
- **D5 Near-dup rate.** Per round, fraction of picks whose first-40-char lower-cased key already appears in the labelled set or earlier in the same batch.
- **D6 Sub-category strata.** Second-level values with fewer than `2 x test_per_stratum` (1000) deduped titles merge into `other`; `uncategorised` and `other` are strata like any other (test takes min(500, available)).
- **D7 Fetch.** The raw 4 GB file is streamed over HTTP with Range-resume and reduced on the fly to a slim JSONL (the workstation has 9 GB free); the raw file is never stored. A local path is accepted for the cluster.
- **D8 Run grid file layout.** `data_processed/scale/runs/<backbone>/b<batch>/<sampler>_seed<k>.json`; base models cached under `data_processed/scale/base_models/<backbone>/seed<k>/`.

## Review Focus

- A category-less / malformed `categories` field (None, string, list of length 1) must land in `uncategorised`, not crash the fetch.
- The labelling server dying, answering HTTP 500, or returning non-JSON mid-run: the driver must abort and leave no zero-entity rows for those titles (Task 3).
- A run killed mid-round and resumed must produce the same later picks and not double-count labels (Task 6).
- Pool smaller than the batch, titles that tokenise to nothing, or a model that predicts no entities (zero gradient): BADGE must still return exactly `min(B, n)` unique picks (Task 4).
- An ASIN or normalised title that is in test/dev must never be in the pool, and an existing-88k ASIN that is also duplicated by a new row must keep the existing one (Task 2).

---

## File Structure

- Create `ecommerce_ner/scale_data.py`: metadata parsing, streaming fetch, dedupe, strata, splits, manifest.
- Create `ecommerce_ner/scale_labels.py`: raw-label I/O, alignment to the Studio schema, failure report, annotator check.
- Create `ecommerce_ner/badge_fast.py`: batched BADGE embeddings (spaCy and transformer), torch k-means++.
- Create `ecommerce_ner/scale_study.py`: study data, backbones, loss evaluation, `run_scale_run`, timing projection.
- Create `scripts/llm_gold/label_at_scale.py`: stdlib-only multi-server labelling driver.
- Create `scripts/cluster/label_scale.sbatch`, `scripts/cluster/badge_scale.sbatch`.
- Create `experiments/scale_prep.py`, `experiments/badge_scale.py`, `experiments/badge_scale_report.py`.
- Modify `ecommerce_ner/cli.py` (`EXPERIMENT_RUNNERS`), `pyproject.toml` (optional `scale` extra), `AGENTS.md`.
- Tests: `tests/test_scale_data.py`, `tests/test_scale_labels.py`, `tests/test_badge_fast.py`, `tests/test_scale_study.py`, `tests/test_scale_runner.py`.

---

### Task 1: Environment

**Files:** Modify `pyproject.toml` (extra `scale = ["torch", "scipy"]`).

- [ ] **Step 1:** `uv venv --python 3.12 .venv`; `uv pip install --python .venv/bin/python -e . pytest spacy==3.8.15 scipy` (use a PyPI mirror via `--index-url` if the default is slow), then the `en_core_web_sm-3.8.0` wheel and CPU torch (`--index-url https://download.pytorch.org/whl/cpu`).
- [ ] **Step 2:** `.venv/bin/python -c "import spacy, torch, scipy; spacy.load('en_core_web_sm')"` succeeds; `.venv/bin/pytest -q tests/test_pipeline.py -p no:cacheprovider` passes.
- [ ] **Step 3:** Try `.venv-trf` per `experiments/train_transformer.py`; record what could and could not be installed.

### Task 2: Fetch, dedupe, strata, splits

**Files:** Create `ecommerce_ner/scale_data.py`, `experiments/scale_prep.py` (subcommands `fetch`, `split`), `tests/test_scale_data.py`.

**Interfaces (produces):**
- `normalise_title(title: str) -> str` (lower-case, whitespace collapsed).
- `sub_category(categories: Any) -> str` (`categories[1]` of a list, else `UNCATEGORISED`; tolerates None/str/short lists).
- `parse_meta_line(line: str, min_title_len: int = 5) -> Optional[Dict[str, Any]]` with keys `parent_asin, title, store, main_category, categories (list), subcategory_raw, rating_number`; None for bad JSON, missing asin, short title.
- `stream_metadata(source: Union[str, Path], out_path: Path, min_title_len: int = 5, flush_bytes: int = 64 << 20) -> Dict[str, int]`: reads a URL (Range-resumable via `<out_path>.state.json` = bytes consumed + output size) or local file, appends slim JSONL, returns counters (`lines, kept, dropped_short, dropped_bad`).
- `dedupe_exact(rows: Sequence[Dict], prefer: AbstractSet[str] = frozenset()) -> Tuple[List[Dict], int]`: first row per normalised title, but a row whose `parent_asin` is in `prefer` wins over earlier non-preferred ones.
- `assign_strata(rows: List[Dict], min_stratum: int) -> Dict[str, int]`: sets `row["stratum"]` (`uncategorised`, rare to `other`), returns counts.
- `make_splits(rows, existing_asins, seed=42, test_per_stratum=500, dev_size=5000, pool_new=400_000) -> Splits` (dataclass: `test, dev, pool: List[Dict]`, `manifest: Dict`); `write_splits(splits, out_dir)`, `load_split(out_dir, name) -> List[Dict]`.
- `load_existing_asins(csv_path) -> Set[str]` (pandas `usecols=["parent_asin"]`, chunked).

- [ ] **Step 1: tests (write first, see them fail):**
  - `test_parse_meta_line_variants`: categories list of 3 -> `Cases...`; `["Cell Phones & Accessories"]`, `None`, `""`, `"a string"` -> `uncategorised`; short title and bad JSON -> None.
  - `test_dedupe_prefers_existing`: two rows with titles differing only in case/whitespace, the later one in `prefer` -> kept; counts returned.
  - `test_assign_strata_merges_rare`: counts below `min_stratum` become `other`; uncategorised kept.
  - `test_make_splits_disjoint_and_stratified`: synthetic 6k rows, 4 strata + uncategorised; test has `min(500, n)` per stratum (use `test_per_stratum=20`), dev size exact, pool disjoint from test/dev by asin AND normalised title, all `existing_asins` not in test/dev are in the pool, `pool_new` cap respected, same seed -> identical output, different seed -> different, manifest records seed and counts.
  - `test_stream_metadata_local_and_resume`: local file of 10 lines; run with a state file simulating a partial run (first 4 lines consumed) -> output equals a clean run; no duplicated rows.
- [ ] **Step 2:** run, expect FAIL (module missing).
- [ ] **Step 3:** implement. Streaming from URL: `urllib.request` with `Range: bytes=<offset>-`, read in 1 MB blocks, split on newlines, carry the partial last line, persist the state every `flush_bytes`; retry the connection up to 20 times with backoff on reset (the HF CDN resets long streams).
- [ ] **Step 4:** run tests, expect PASS. Then implement `experiments/scale_prep.py fetch|split` (argparse, Rich progress, defaults under `data_processed/scale/`) and run `fetch` on the real Cell Phones file in the background (about 4 GB at 3 MB/s), then `split` on the slim output; save the manifest.

### Task 3: 9B labelling driver, finalize, failure report, annotator check

**Files:** Create `scripts/llm_gold/label_at_scale.py`, `ecommerce_ner/scale_labels.py`, `scripts/cluster/label_scale.sbatch`, `tests/test_scale_labels.py`; extend `experiments/scale_prep.py` (`inputs`, `finalize`, `check-annotator`).

**Interfaces (produces):**
- `label_at_scale.py` (stdlib only, Python 3.6 compatible, imports `annotate` from its own directory): `python label_at_scale.py --input inputs.jsonl --output labels.jsonl --servers URL [URL...] --workers-per-server 12 --max-consecutive-errors 20 [--limit N]`. Input rows `{id, text, brand_hint, category}`. Output rows (append-only JSONL): success `{id, text, entities: [{text,label}], model, finish_reason, latency_s, usage, prompt_version, error: null}`; failure `{id, text, entities: null, error: "<reason>", prompt_version}`. Functions: `prompt_version() -> str` (sha1 of system prompt + few-shot + schema, prefixed `v1-`), `parse_response(resp: dict) -> List[Dict]` (raises `BadResponse` on non-JSON, missing `e`, unknown code, `finish_reason == "length"`), `run_labelling(records, output, servers, ..., call=call_llm) -> Dict` with an injectable `call` for tests. Resume skips ids with a success row. A server whose consecutive failures reach the limit is retired (its in-flight item goes back to the queue); all servers retired = abort, exit code 2. Exit code 1 if any title ended as failure, 0 only if all succeeded. Prints a final summary (ok, failed, zero-entity rate, rec/s).
- `scale_labels.py`: `load_labels(path) -> Tuple[Dict[str, Dict], Counter]` (last success per id; counts failures), `finalize_labels(inputs, labels, nlp) -> Tuple[List[Dict], Dict]` (Studio rows: `parent_asin, text, brand_hint, category (main), subcategory, split, entities [[s,e,label]], action "llm_gold", annotator "qwen3.5-9b", prompt_version, unaligned_mentions, timestamp` via `scripts/llm_gold/gold_data.align_mentions`; report with counts, failures, unaligned rate, zero-entity rate, label counts), `failure_report(...)`, `annotator_check(labelled, gold) -> Dict` (micro mention F1 on exact `(start, end, label)` and per-label F1 of 9B vs `gold_test.json`).

- [ ] **Step 1: tests:** `test_parse_response_rejects_garbage` (non-JSON, `{}` , bad code, finish_reason length -> `BadResponse`; `{"e": []}` is a valid empty result); `test_driver_records_failures_not_empty` (fake `call` raising for one title -> a failure row, no row with `entities == []` for it, exit code 1); `test_driver_aborts_when_all_servers_die` (fake call always raising -> aborts after `max_consecutive_errors`, exit code 2, titles unattempted get no rows); `test_driver_resume_skips_done_and_retries_failures`; `test_multi_server_split` (two fake servers each serve a share, one dying mid-run hands its items to the other); `test_finalize_alignment_and_schema` (mention strings aligned to char offsets, fields present, `annotator`, `prompt_version`); `test_annotator_check_f1` (identical -> 1.0, one differing span -> expected value).
- [ ] **Step 2-4:** run (FAIL), implement, run (PASS).
- [ ] **Step 5:** `label_scale.sbatch` per CLUSTER.md: 4 independent 1-GPU 9B server jobs (reuse `serve_llm_1gpu.sbatch` with `PORT`), plus one CPU client job template that waits for the four servers and runs the driver; document tunnel-less operation (client on a compute node inside the cluster via `srun --jobid --overlap` or its own CPU job reading server host:port files from `/home2`).

### Task 4: Batched BADGE embeddings and GPU k-means++

**Files:** Create `ecommerce_ner/badge_fast.py`, `tests/test_badge_fast.py`.

**Interfaces (produces):**
- `batched_gradient_embeddings(nlp, texts: Sequence[str], batch_size: int = 256, dtype=np.float32) -> Tuple[np.ndarray, np.ndarray, List[List[Tuple[int,int,str]]]]`: returns `(G float32 [n, nO*nH], pseudo_loss [n], predicted spans per title)`; rows for titles with no tokens are all-zero with loss 0. Same pseudo-label convention as `BadgeSampler.gradient_embedding` (greedy prediction, ner pipe only, dropout 0, no weight update, grads cleared).
- `scoring_layer(nlp) -> Dict` describes the BADGE layer (`kind` upper|lower, dims); `batched_gradient_embeddings` handles both (D3). `ner_oracle_losses / ner_oracle_loss(nlp, examples)`: eval-mode per-title oracle loss; `walk_oracle`: the shared batched transition walk; `make_examples(nlp, items)`.
- `kmeanspp_torch(X, k: int, seed: int, device: Optional[str] = None, chunk: int = 65536) -> List[int]`: first index = largest squared norm, then D² sampling; float64 cumulative sum, seeded `torch.Generator`; same degenerate fallback as `al_strategies.kmeanspp_seeding` (all remaining points coincide with a centre: fill with unchosen indices in a seeded permutation); returns exactly `min(k, n)` unique indices.
- `pick_badge(G: np.ndarray, k: int, seed: int, device=None) -> List[int]`.
- `pick_random(n: int, k: int, seed: int) -> List[int]`.

- [ ] **Step 1: tests (with a tiny spaCy model trained on 60 synthetic titles in a fixture, `tmp_path`):**
  - `test_batched_equals_per_title`: 25 titles incl. one empty string and one title the model predicts no entities for; `BadgeSampler(model).gradient_embedding(t)` vs batched rows `np.allclose(atol=1e-5, rtol=1e-4)`, losses allclose, predicted spans equal; also invariance to `batch_size` (1 vs 7 vs 256).
  - `test_kmeanspp_first_pick_and_determinism`: first index equals numpy `kmeanspp_seeding`'s first; same seed twice -> identical; different seed -> different; unique indices; `k > n` returns n.
  - `test_kmeanspp_distribution_matches_numpy`: 6 points, many seeds: empirical frequency of the second pick from `kmeanspp_torch` and from the numpy function both within 0.03 of `d2/sum(d2)`.
  - `test_kmeanspp_degenerate`: duplicate rows -> still k unique indices.
  - `test_pick_badge_zero_gradients`: all-zero G -> returns k unique indices without error.
  - `test_lower_gradient_matches_autograd` and `test_lower_preactivation_matches_spacy_state_vector`: the `use_upper=false` head (CNN tok2vec, as in the transformer config) against torch autograd and against spaCy's own state vector; `tests/test_scale_transformer.py` (skipped outside `.venv-trf`) runs the real `TransformerBackbone` on a tiny RoBERTa built offline.
- [ ] **Step 2-4:** run (FAIL), implement, run (PASS). Implementation notes: walk the batch with `ner.moves.init_gold_batch`, `ner.model.begin_update`, `stepwise.attrs["dropout_rate"] = 0.0`; at each step capture the input of the scoring layer by wrapping its `begin_update` (spaCy CNN: `upper`; transformer: per-slot token vectors from the state token ids) and accumulate `d_scores[j]^T h[j]` into the row of the title the state belongs to (index by position in `states`); read the `get_batch_loss` d_scores per state. Normalisation must match per-title evaluation (check `get_batch_loss` for batch-size scaling and undo it if present).

### Task 5: Study core (data, backbones, losses, one run)

**Files:** Create `ecommerce_ner/scale_study.py`, `tests/test_scale_study.py`.

**Interfaces (produces):**
- `ScaleData` dataclass `{pool, dev, test, test_by_asin}` of Studio-schema rows (entities as `[s,e,label]`, `category` = main, `subcategory` = stratum); `ScaleData.load(labelled_dir) -> ScaleData`; `eval_items(items) -> List[Dict]` (sets `category` = subcategory so `evaluate_detailed` reports per sub-category).
- `ScaleRunConfig` dataclass: `backbone ("spacy"|"transformer"), sampler ("badge"|"random"), seed, n_base=50_000, batch, n_rounds, epochs, patience, learn_rate, train_batch_size, trf_model, trf_epochs, trf_titles_per_step, trf_warmup, embed_batch_size, embed_dtype`.
- `make_docs(nlp, items) -> List[Example]`, `ner_oracle_loss(nlp, examples, batch_size=256) -> float` (mean per title; eval mode, dropout 0, grads cleared; same quantity as `losses["ner"]` in `nlp.update`), `Backbone` protocol with `train(items, dev, workdir, seed) -> (nlp, info)`, `embed(nlp, texts) -> np.ndarray`, `load(path)`; implementations `SpacyBackbone`, `TransformerBackbone` (spaCy training API via `configs/transformer_ner.cfg`, as `experiments/train_transformer.py` does, labels file written to the run's workdir).
- `get_base_model(cfg, data, backbone, cache_dir) -> Tuple[nlp, base_items]` (fcntl lock, atomic rename, marker with spec; ProtocolMismatch-style `ValueError` if the cached spec differs).
- `run_scale_run(cfg, data, backbone, cache_dir, out_path, resume=True) -> Dict`: round 0 = base model, then per round: pick `batch` from the unlabelled pool (badge: embeddings of the unlabelled pool then `pick_badge`; random: `pick_random`), add their 9B labels, retrain from scratch, evaluate. Curve entry per round: `round, labels, train_loss, test_loss, dev_f, test (evaluate_detailed incl. per_label, per_category), epochs, time_train_s, time_pick_s, selected {n, by_stratum, near_dup_rate, asins}`. The JSON is rewritten after every round with `complete: false`; resume reloads `labelled` ids from it and continues; `complete: true` at the end plus `auc_test_loss`, `auc_f`, `final_*`.
- `project_cost(timings: Dict, grid: Dict) -> Dict`: projected CPU-hours / GPU-hours of the full grid from measured per-round train, pick and eval times.

- [ ] **Step 1: tests:** `test_ner_oracle_loss_matches_update` (tiny model, dropout 0: loss from `ner_oracle_loss` summed equals `losses["ner"]` of an `nlp.update(..., drop=0.0, sgd=None)` call on the same batch up to 1e-4, and is positive and decreases after training); `test_run_scale_run_tiny` (mock data of 300 titles, `n_base=40`, `batch=20`, `n_rounds=3`, 1 epoch, both samplers: curve length 4, labelled sets grow by exactly 20 with no repeats, picks never from test/dev, round-0 entry identical for both samplers, per-sub-category metrics present, `selected.by_stratum` sums to 20); `test_resume_equals_clean_run` (run 3 rounds clean; run 2 rounds, kill, resume: same later `asins`); `test_base_model_cache_spec_mismatch`; `test_project_cost_arithmetic`; `test_transformer_schedule` (`max_steps` formula).
- [ ] **Step 2-4:** run (FAIL), implement, run (PASS). The transformer backbone is exercised in tests only through its schedule/config-building functions unless `spacy_transformers` + a local `roberta-base` are available.

### Task 6: Runner, timing mode, learning curve

**Files:** Create `experiments/badge_scale.py`, `tests/test_scale_runner.py`.

**Interfaces:** subcommands `run` (`--backbone`, `--batches 10000 5000 1000`, `--seeds`, `--samplers badge random`, `--workers`, `--tag`, `--data-dir`, recipe args), `timing` (one seed, one round per batch size, both backbones; prints projected cost of the full grid for the seed counts given; writes `timing.json`), `learning-curve` (random-only, labelled sizes 1k/5k/10k/25k/50k, one seed, spaCy by default, writes `learning_curve.json`). `ProtocolMismatch` when an existing run file's stored config differs from the requested one (keys: every `ScaleRunConfig` field + `n_rounds`); `protocol.json` kept as `protocol_<timestamp>.json` when it changes; `build_jobs`, `run_path`, `config_mismatches` follow `level2_samplers.py`.

- [ ] **Step 1: tests:** `test_build_jobs_skips_complete_runs_and_resumes_partial`; `test_protocol_mismatch_raises`; `test_run_path_layout`; `test_timing_projection_output` (uses a stub run function; output lists per-batch-size cost and flags cells above 168 CPU/GPU-hours-per-allowance as "needs owner sign-off"); `test_learning_curve_sizes`.
- [ ] **Step 2-4:** run (FAIL), implement, run (PASS). Parallelism across runs with `ProcessPoolExecutor` (spawn), threads pinned to 1 per worker like the other runners; a worker count that would exceed the CPU allowance is refused.

### Task 7: Report generator

**Files:** Create `experiments/badge_scale_report.py`, `tests/test_scale_report.py`.

**Interfaces:** `python experiments/badge_scale_report.py --runs-dir data_processed/scale/runs [--out docs/BADGE_SCALE_REPORT.md --plots-dir docs/badge_scale]`. Functions: `load_scale_runs(dir) -> List[Dict]` (complete runs only; counts incomplete), `paired_by_seed(runs, backbone, batch) -> Dict[seed, (badge_run, random_run)]`, `curves(runs, metric)` (mean and 95% CI via `study_stats.mean_ci`, per labels), `auc(run, metric)` (via `simulation._learning_curve_auc`), `gap_table` (per-seed BADGE minus random on final and AUC for test loss, F1), `wilcoxon_rows` (`study_stats.paired_wilcoxon` on test-loss AUC and F1 AUC; both reported, none promoted), `seeds_won`, `subcategory_gap` (final-round F1 BADGE - random per stratum, mean over seeds with CI), `oversampling_table` (share of each sub-category among BADGE picks vs random picks). Plots with matplotlib if importable (curves, per-seed gap, sub-category gap), otherwise tables only; Markdown always written, seed counts shown wherever a number appears.

- [ ] **Step 1: tests** with synthetic run JSONs in `tmp_path`: 8 seeds where BADGE is better by a known amount: `seeds_won == 8`, Wilcoxon `mean_diff` equals the planted gap, sign convention (loss: lower is better; table says "BADGE better in N/8"), missing seed partner is excluded and reported, Markdown contains every section header, no plot dependency needed for the test.
- [ ] **Step 2-4:** run (FAIL), implement, run (PASS).

### Task 8: CLI wiring, docs, cluster scripts, full verification

**Files:** Modify `ecommerce_ner/cli.py`, `AGENTS.md`; create `scripts/cluster/badge_scale.sbatch`.

- [ ] **Step 1:** add `EXPERIMENT_RUNNERS` entries `scale-prep`, `badge-scale`, `badge-scale-report`; update the `experiment` help string; a test in `tests/test_scale_runner.py` that the three names resolve to existing scripts.
- [ ] **Step 2:** `badge_scale.sbatch` (1 GPU 2080 Ti, `--constraint=2080ti`, CPUs/RAM sized for N workers, venv on `/ssd_scratch` with torch cu124 + spacy-transformers, `STUDY_CMD`-style command like `study_cpu.sbatch`, sourcing the profile before `set -eu`, log on `/home2`).
- [ ] **Step 3:** add the AGENTS.md section (modules, data layout, commands, gotchas) and update the layout block and test count.
- [ ] **Step 4:** run `.venv/bin/pytest -q tests/ -p no:cacheprovider`; record real numbers; run `timing`-mode smoke on mock data and the fetch/split on the real file if the download finished.

---

## Execution notes (what changed while building; the builder's report lists the deviations)

- Real data: the 70 distinct second-level values give only **8 strata** at the 1,000-title merge threshold (not about 15): a 4,000-title test set. `scale-prep split --min-stratum` changes it.
- `EcommerceNERTrainer.train` cannot start from `EcommerceNERModel.create_blank` (E022, no `O` move until `initialize`): the spaCy backbone initialises explicitly, seeding first.
- `spacy train` evaluates only at multiples of `eval_frequency`: `transformer_schedule` rounds `max_steps` up.
- Workers are forked, not spawned (spawned workers cannot unpickle the runner's functions under `ecommerce-ner experiment`).
- `pyproject.toml` needed `[tool.setuptools.packages.find]` for `pip install -e .` to work on the flat layout.
