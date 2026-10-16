# BADGE vs random at scale — design

Date: 2026-10-16. Status: draft for review.

## 1. Intent

The question this milestone answers: **can BADGE reliably beat random sampling for
product-title NER?** The earlier Level-2 study (docs/STUDY_REPORT.md) ran at toy scale
(100 seed labels + 10 rounds of 50, gold pool of 6.2k titles) and found BADGE ahead of
random by only +0.003..+0.006 AUC — too small to call. This milestone re-runs the
comparison at realistic scale (a 50k-title base model, batches of thousands), on two
backbones, and produces loss and F1 learning curves that show the gap (or its absence).

There is no pass/fail threshold set in advance. The owner will judge from the metrics
and plots, so the reporting has to make "reliably" visible: per-seed paired gaps, not
just means.

Later milestones (not this one, see §9): the whole catalogue with a larger label set,
and other tasks such as question answering on the same data.

## 2. Goals

1. LLM-label a pool of roughly 400–500k Cell Phones & Accessories titles with the 5
   existing labels.
2. Run BADGE vs random from a 50k random base set (n₀), adding batches of 10k, 5k and
   1k, on:
   - the current spaCy CNN NER architecture;
   - a roberta-base transformer NER (`configs/transformer_ner.cfg`, never run so far).
3. After every round, record training loss, test loss and test F1, overall and per
   sub-category.
4. Produce plots and tables that let the owner judge whether BADGE beats random, and on
   which sub-categories.

## 3. Non-goals and anti-goals

**Non-goals:**
- Other Amazon categories.
- New entity labels (TECH_SPEC, SIZE, …).
- Question answering.
- Other AL strategies (margin, uncertainty, LTR, …).
- The Judge-gated closed loop.
- The production retrain path.

**Anti-goals** (would make the result worthless even if everything runs):
- **Mixed annotators.** No 35B labels in the train or test data of the study (see §5.2).
- **Unpaired comparisons.** BADGE and random of the same seed must share the base set,
  base model, test set, training recipe and annotator.
- **Approximations someone could blame for the result.** BADGE is run exactly (Ash et
  al. 2020 k-means++ seeding on full gradient embeddings, no random projection, no
  pool pre-filtering).
- **Silent annotator failures.** The 9 Oct `llm-v2` run was invalidated by a network
  outage that made Judge calls fail quietly. Labelling must abort or retry loudly,
  never write empty labels.
- **Test leakage.** No test or dev title — or exact-duplicate title text — may appear in
  the pool.

## 4. Constraints

- **GPUs.** At most **4 GPUs at once** on ada (RTX 2080 Ti, 11 GB). They are shared
  between labelling, transformer training and BADGE picking.
- **CPUs.** spaCy training runs on CPU. Ada's CPU QOS cap is 40 CPUs (see CLUSTER.md).
- **Labeller.** No LLM larger than **Qwen3.5-9B** (`serve_llm_1gpu.sbatch`, UD-Q5_K_XL,
  ~1.06 titles/s per GPU at 12 parallel slots). The 35B is too slow.
- **Disk.** `/share1/$USER` was over its soft quota (103/100 GB, grace from 2026-10-09).
  Raw metadata, labels and pool caches go to `/home2/$USER` or `/ssd_scratch`. Read
  CLUSTER.md before any cluster work.
- **Deadline.** None.
- **Local environment.** The `.venv` described in AGENTS.md no longer exists; recreate
  it with uv (Python 3.12, spaCy 3.8.15). The transformer needs the separate
  `.venv-trf` described in `experiments/train_transformer.py`.

## 5. Decisions

### 5.1 Made by the owner

| Decision | Choice |
|---|---|
| Domain | Cell Phones & Accessories only |
| Labels | the existing 5: BRAND, PRODUCT_TYPE, COMPATIBLE_DEVICE, MATERIAL, COLOR_ATTR |
| Data source | Amazon Reviews 2023 on Hugging Face (`McAuley-Lab/Amazon-Reviews-2023`, `raw/meta_categories/meta_Cell_Phones_and_Accessories.jsonl`; ~1.3M items per the dataset card; `products.csv` is an ordered subsequence of this file) |
| Annotator | the Qwen3.5-9B LLM labels every pool title; the simulated annotator reveals those labels when a title is picked |
| Samplers | BADGE vs random |
| Backbones | spaCy CNN NER and roberta-base transformer, same protocol |
| Base set | n₀ = 50k |
| Batch sizes | 10k, plus 1k and 5k |
| Metrics | training and test loss curves (the replication target), compared BADGE vs random |
| BADGE picking | on the GPU |
| Success criterion | none fixed in advance; judged from the metrics and plots |

### 5.2 My calls (owner to check)

1. **Pool size.** Roughly 400k new titles plus the existing 88k, drawn at random from
   the deduplicated metadata file, so a run's labelled set at its end (50k base + 50k
   picked = 100k) stays well below the pool (~5× larger).
2. **One annotator for everything.** The 9B relabels everything: the new pool, the
   existing 88k titles, and the study's dev and test sets. The existing 35B gold is used
   only as a secondary check of the final models, never mixed into training or the
   primary test set.
3. **Annotator check.** Before the large run, label the 500-title `gold_test` with the
   current 9B prompt and confirm mention F1 vs 35B gold is still ~0.80. Optionally try a
   shorter few-shot prompt for speed, and adopt it only if F1 does not drop. Do not use a
   smaller model.
4. **Sub-category split.**
   - **Which field:** the sub-category is the second level of the raw metadata's
     `categories` path, e.g. `Cell Phones & Accessories > Cases, Holsters & Sleeves >
     Basic Cases` → `Cases, Holsters & Sleeves`.
   - **Where it exists:** this field is filled in for ~83% of rows in a first-842-row
     sample of the raw HF file. It is **empty in `products.csv`**, which lost it in
     conversion, so take it from the raw file for every title, the existing 88k
     included.
   - **Not `main_category`:** this is not what `gold_test_strat` / `strata.py` use.
     They use `main_category`, the storefront label, 80% "Cell Phones & Accessories".
     Keep `main_category` as a recorded field but do not stratify on it.
   - **Titles with no path, and rare ones (my call):** titles without a `categories`
     path form their own "uncategorised" stratum. Second-level values with too few
     titles for a 500-title test stratum are merged into "other".
   - **Both levels (owner, 16 Oct):** every title records its level-2 group
     (`categories[1]`) and its level-3 group (`categories[1] > categories[2]`), and
     results are reported at both levels. The test set is stratified on level 3,
     which nests in level 2: a rare level-3 value falls back to its level-2 group,
     and a still-rare one goes to "other". On the real data this gives 30 level-3
     strata, so 15,000 test titles, and 8 level-2 groups.
5. **Test and dev sets.**
   - **Test:** a fixed test set stratified by sub-category, 500 titles per stratum
     (about 15 strata, about 7.5k titles). The number of strata follows what the data
     supports.
   - **Dev:** a random 5k for early stopping.
   - Both are carved out before the pool, after deduplication, and are never sampled.
6. **Retraining.** Retrain from scratch on all labelled data every round, following the
   BADGE paper's protocol, not fine-tuning with replay. Same epochs, learning rate and
   early stopping for both samplers. The fine-tune/replay path stays for the production
   loop.
7. **Start model.** Each spaCy round starts from a blank `en` pipeline with a fresh
   5-label NER, not from `en_core_web_sm`. The current models carry the 18 OntoNotes
   labels (23 labels, 94 actions), so BADGE gradients would partly cover labels never
   trained. If a one-seed check shows blank-start F1 is clearly worse than the
   `en_core_web_sm` start at 50k, revisit.
8. **Total budget.** Every run grows from 50k to 100k labels, so batch sizes are compared
   at equal total labels:

   | Batch size | Rounds |
   |---|---|
   | 10k | 5 |
   | 5k | 10 |
   | 1k | 50 |

9. **Seeds.**
   - **spaCy:** 20 seeds.
   - **Transformer:** 6–10 seeds, set after timing one run. With ≤ 5 seeds a paired
     Wilcoxon cannot reach p < 0.05.
   - **1k-batch transformer:** may get fewer seeds if it is too expensive. Report the
     seed count wherever results appear.
   - Each seed draws its own random 50k base set and trains one base model, shared by
     both samplers.
   - **Run order and pruning (my call):**
     1. Timing runs first: one seed, one round of each batch size, both backbones.
     2. Then 10k batches on both backbones, then 5k, then 1k.
     3. Before launching the 1k cells (or any cell whose projected cost is more than
        about a week of the 4-GPU / 40-CPU allowance), the builder reports the projected
        cost and a proposed seed count to the owner.
     - **Seed floor:** no cell drops below 6 seeds.
10. **Loss definitions.**
    - **Test loss:** the NER component's loss (the same transition-oracle loss spaCy
      optimises), computed in eval mode on the fixed test set and reported per title.
    - **Training loss:** the same loss on the run's current labelled set after training,
      also in eval mode, so it is comparable across rounds (not the noisy running
      training loss).
    - **F1:** entity F1 alongside both losses, using `evaluation.evaluate_detailed` (micro,
      macro, per-label, per-sub-category).
11. **BADGE embedding.**
    - **Definition:** the gradient of the pseudo-labelled loss w.r.t. the NER head's final
      scoring layer, as in `BadgeSampler.gradient_embedding`.
    - **Transformer caveat:** the transformer config uses `use_upper = false`, so its
      final scoring layer is a different object. Define the layer explicitly per
      backbone.
    - **Selection:** k-means++ seeding (`selection="kmeanspp"`) runs on the GPU (torch)
      over the full pool's embeddings. Estimate: ~8 GB of float32 for 350k × 6k, ~15 ms
      per pass on a 2080 Ti, a few minutes for 10k picks. Use float16 storage or chunked
      passes if memory is tight.
12. **Reporting.**
    - **Plots:**
      - mean ± 95% CI learning curves (train loss, test loss, F1 vs labels) for BADGE vs
        random, per backbone and batch size;
      - per-seed BADGE-minus-random gap;
      - per-sub-category F1 gap at the final round.
    - **Tables:**
      - number of seeds BADGE wins;
      - paired Wilcoxon (`study_stats`) on the area under **both** the test-loss curve
        and the F1 curve. Loss is the replication target, F1 is what the earlier
        study used. Neither is promoted to the single headline, because the owner
        judges from the plots;
      - which sub-categories BADGE oversamples vs random.

## 6. Pipeline (in order)

1. **Fetch.** Download the Cell Phones metadata from HF to `/home2` or scratch. Extract
   `parent_asin`, `title`, `store`/brand and `categories`. Drop empty or very short
   titles (`min_title_len=5`, as in `data_loader`). Deduplicate exact title text (case-
   and whitespace-normalised).
2. **Split.** Carve out the stratified test set and the dev set. Sample the pool at
   random from the rest. Keep the existing 88k titles in the pool unless they fall in
   test or dev.
3. **Check the annotator** (§5.2 item 3).
4. **Label.** Label test, dev and pool with four 1-GPU 9B servers in parallel. Expect
   about 30–35 h for ~490k titles.
   - **Resumable:** append-only per-title output; skip titles already done.
   - **Fail loudly:** abort on repeated server failure; record unparseable responses as
     failures, not as zero entities.
   - **Gate:** report the failure count; it must be ~0 before the study starts.
   - **Output:** the existing Studio annotation schema, plus `annotator: qwen3.5-9b` and
     the prompt version.
5. **Cache.** Build the pool caches (record cache + DocBins), like
   `ecommerce-ner cache-records`.
6. **spaCy runs.** For each seed:
   1. Train the base model on its 50k.
   2. For each batch size, run BADGE and random rounds up to 100k. Train on CPU; compute
      BADGE gradient embeddings and do the k-means++ picks on GPU.
   3. Log train loss, test loss and F1 after every round.
   - **Resumability:** like the Level-2 runner — one JSON per run, config stored,
     `ProtocolMismatch` on resume.
7. **Transformer runs.** The same protocol on GPU, after labelling frees the GPUs. Time
   one round first, then fix the seed count.
8. **Report.** Generate a report in the style of `experiments/make_report.py`, with the
   plots and tables of §5.2 item 12.

## 7. Known costs and risks

- **BADGE embedding throughput.** `BadgeSampler.gradient_embedding` handles one title
  at a time in Python. Over ~430k pool titles, every round, for every BADGE run, that is
  likely the dominant cost — more than training or picking. It needs batching: per-title
  gradients are a sum over decoding steps of (softmax − one-hot) ⊗ hidden state, so they
  can be computed from captured per-step scores and hidden states for a whole batch
  without per-title backprop. Equivalence to the current function must be tested.
- **1k batches.** 50 rounds × retrain from scratch is the most expensive cell,
  especially for the transformer. Rounds can be checkpointed and resumed; seeds can be
  trimmed (§5.2 item 9).
- **Saturation.** At 50k labels the spaCy curve may already be flat, so BADGE and random
  could look identical. That is a valid result, but run a cheap random-only learning
  curve first (1k, 5k, 10k, 25k, 50k on one seed) to show where n₀ sits on the curve.
  The owner may want an extra smaller-n₀ setting if the curve is flat.
- **Annotator noise.** 9B labels agree with 35B gold at mention F1 ~0.80. Both samplers
  see the same annotator, so the comparison is fair, but absolute F1 and loss are
  against 9B labels. The 35B secondary check (§5.2 item 2) shows how far that shifts.
- **Near-duplicates.** Amazon has many near-identical titles (colour or size variants).
  Exact-dup removal does not catch them, so random sampling may waste labels on
  variants. This is part of what BADGE is supposed to fix, so do not remove them beyond
  exact dups — but report the near-dup rate of each sampler's picks if cheap.

## 8. Left to the builder

- Code layout: a new `experiments/` runner vs extending `simulation.py`.
- The torch implementation of k-means++ and of batched gradient embeddings.
- Epochs, learning rate and early-stopping settings, the same for both samplers and
  recorded in the run config. The transformer starts from the config's settings.
- Slurm job layout within the 4-GPU / 40-CPU caps.
- The exact sub-category strata, reusing `strata.py` where it fits.
- Plot styling.

## 9. Later milestones (for context only)

- A larger dataset across the whole catalogue (several Amazon categories) with a larger
  label set designed to fit all of them.
- A deeper model (done here with roberta-base, 12 layers) and the gap between BADGE and
  random as depth and pretraining change.
- Alternative tasks on the same data, such as question answering.
