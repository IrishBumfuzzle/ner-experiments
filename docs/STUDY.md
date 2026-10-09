# The comparison study: how to run it

This is the implementation of the *Research & Implementation Plan*
(26 Sep 2026). It maps each roadmap phase to code, gives the commands for each
study level, and records the decisions taken where the plan left a choice
open. Numbers live in `docs/STUDY_RESULTS.md`, which is generated.

**Status (9 Oct 2026).** An adversarial audit in October found 31 defects
(all fixed, each with a regression test in `tests/test_audit_fixes*.py` and
`tests/test_level1_extra.py`). Several of them change results, so the first
full run of 30 Sep (last section) is partly **superseded**; the **v2 sweeps**
that replace it have finished (9 Oct 2026), except as noted below.

**v2 results (summary; details and numbers in `docs/STUDY_REPORT.md`, tables in `docs/STUDY_RESULTS.md`).**
Level 2 (20 seeds, replay 0.8): only BADGE (+0.0058 AUC vs random, k-means++ variant +0.0042) and margin (default beam, +0.0033) beat random;
every uncertainty / diversity / core-set / committee sampler is at or below it, and the online-LTR sampler (11 of 20 seeds, the cluster run was stopped) is
-0.0043 below random (p = 0.024). Level 3 with the simulated Judge (6 seeds): A3, A3-LTR and A1 are tied with random on F1 and lower stratified category variance by about 0.01;
Level 3 with the real 9B Judge (`llm-v2`) is **invalid beyond rounds 1-2** (network outage; Judge failed in every call from round 5), so only round-1 Judge (P 0.73 / R 0.77) and KG numbers (auto-ingest
precision 0.965) are reported. The transformer backbone was not run.

## The October audit in one place

| Fix | Effect on the study |
|---|---|
| `OnlineLTRSampler.feedback` replayed the delayed feedback with the stale scores recorded at play time, so each of the ceil(B/k) steps of a batch took its gradient at stale scores, and w flipped sign every AL round. It now takes each gradient at the **current** w (sigma, sigma_det and gamma stay as played) | The 30 Sep conclusion "LTR tied with random, w barely moves" is **invalid** |
| `GoldOracle` counted corrections against unsnapped gold; it is now `GoldOracle(gold, nlp=...)` and counts against gold snapped to the model's tokens (`gold_spans_for`) | LTR relevance (corrections per item) was biased by boundaries no token-level model can produce |
| `TriagePipeline.kg_spans`: the no-bypass ablation still auto-ingested, and confident spans the Judge flagged were ingested. Fixed; `closed_loop` measures KG precision from `item.ingested` | The 30 Sep Level-3 ablation and KG-precision numbers are **invalid** |
| `agreement-sample` defaults to gold **train**; the Studio persists `purpose`; `filter_trainable` drops `purpose=double_label_agreement`; Studio and CLI retrain also drop gold dev/test items (`active_learning.drop_heldout` / `heldout_keys`); CLI `retrain` early-stops on gold dev when it exists | No held-out gold item can enter a retraining mix |
| Doubt scoring uses the greedy-action confidence (`uncertainty.greedy_action_probs`; `score_texts(confidence="greedy")` is the default). The beam-marginal `score` and the calibrators are unchanged | Uncertainty-driven samplers and `pool_scores.npz` (beam doubt) predate this |
| `evaluation.evaluate_detailed` adds `raw_ents_p/r/f` (vs the unsnapped LLM gold) and `gold_snap_altered_frac`; the primary F1 is unchanged | `ner_gold` on gold test: 0.8428 primary, 0.7818 raw; snapping alters 9.1% of gold spans |
| Start-model cache: file lock + atomic rename + `start_model.json` marker; legacy caches are reused | Parallel workers can no longer read a half-built start model |
| Runners: resume checks the stored config (and Level 2 the `code_version`); earlier `protocol.json` versions are kept | An interrupted sweep cannot silently mix protocols |
| `replay_ratio` default 0.8 everywhere (PipelineConfig, SimulationConfig, CLI, Studio, runners) | Adopts the 30 Sep recommendation |
| Level 1: `alg2_svm` on 1-document queries gives a zero gradient; `alg2_kl` runs in the log domain (no NaN); `--letor-normalize` defaults to `query`; results record `feedback_used_per_round` | Level-1 Algorithm-2 numbers predate this |
| NeighborhoodWatch2 (`zt_nw2`, Zhang & Tewari 2023) is a faithful implementation; at m = 20, n = 5 the theory gamma = eta K V clips to 1, so it plays uniformly | Run it at m = 6, n = 2 (see below) |

## Roadmap → code

| Phase | Deliverable | Where |
|---|---|---|
| 0 | KL learning test fixed; replication of the paper's Figs. 1–3 | `online_ltr.py` (KL estimator, log domain), `experiments/level1_benchmark.py e1` |
| 1 | Gold set | LLM gold in `data_processed/gold/` (`scripts/llm_gold/`, Qwen3.6-35B-A3B); `--text-field full` builds title + features + description inputs |
| 1 | Category-stratified test set | `gold_test_strat` (600 records, 15 categories x 40, disjoint from every gold split): `gold_data.py prepare-strat` → `annotate.py` → `finalize --only-split test_strat` → `strat-report`; `GoldData.test_strat` reports it next to gold test |
| 1 | Annotation guidelines + agreement on 100 items | `docs/ANNOTATION_GUIDELINES.md`, `agreement.py`, `ecommerce-ner agreement-sample` (gold train by default) / `agreement` |
| 1 | Simulation harness | `simulation.py` (`GoldOracle`, `run_simulation`, start-model cache), `ecommerce-ner simulate` |
| 1 | Batch scoring of the 88k pool | `uncertainty.score_pool_csv`, `ecommerce-ner score-pool` |
| 1 | Confidence calibration | `calibration.py`: isotonic, Platt, per-label and `features` (span-feature GBM / logreg); `ecommerce-ner calibrate [--calibrator …] [--gate-z …]` writes `calibration.json` next to the model; tau from the Wilson lower bound of held-out precision |
| 1 | Category strata | `strata.py` |
| 1 | Swap gate on gold | `ActiveLearningOrchestrator.run_cycle(gate_data=…)`; defaults to gold test (else silver), with per-label F1 |
| 2 | `uncertainty-cluster`, faithful BADGE (`badge-kmeanspp`), Core-set, Neyman, online-LTR pool wrapper, random, uncertainty | `al_strategies.py` |
| 2 | Missing-mandatory-entity flag | `uncertainty.doubt_score` (BRAND, PRODUCT_TYPE) |
| 2 | Replay-mix sweep | `experiments/level2_samplers.py --replay-ratios 0.8 0.5 0.25` |
| 2 | Equal-budget tuning of the tunable arms (ltr, uncertainty-cluster, hybrid, margin, neyman) | `experiments/tune_level2.py` → `level2/tuned.json`; `level2_samplers.py --tuned` |
| 3 | `ranking_bandits.py` (incl. NeighborhoodWatch2 `zt_nw2`), environments E1–E4, JSON runner | `ranking_bandits.py`, `ltr_envs.py`, `experiments/level1_benchmark.py` |
| 3 | Equal-budget tuning of the Level-1 arms | `level1_benchmark.py tune` → `tuned.json`; `level1 --tuned` |
| 4 | Spec label `TECH_SPEC` | `EntityTaxonomy(extended=True)`, bootstrap regex bank, `annotate.py --taxonomy extended`; gold set `data_processed/gold_ext/` (dev 499 + test 500 + seeded 1,500-title train subset), model `models/ner_ext_gold`, evaluation `experiments/phase4_eval.py` |
| 4 | Description text | `products.csv` `features_text` / `description_text` are **empty in all 88,046 rows**. Full-text inputs (`title | features | description`) were built from the Amazon Reviews 2023 metadata (`meta_Cell_Phones_and_Accessories.jsonl`; all 2,499 `gold_ext` ids found; `products.csv` is an ordered subsequence of that file) with `scripts/llm_gold/subset_tools.py filter-meta` / `add-descriptions` → `data_processed/gold_full/`, annotated by the 9B model |
| 4 | Transformer backbone (optional) | `experiments/train_transformer.py` + `configs/transformer_ner.cfg` (roberta-base + ner), on the cluster via `scripts/cluster/train_transformer.sbatch` |
| 5 | Priority scorer, confidence gate, KG, Judge, synthetic generator, disagreement pool, curation, scheduler | `strata.demand_score`, `triage.py` (`max_judge` cap), `kg.py`, `judge.py`, `synthetic.py`, `curation.py`, `scheduler.py`, `llm_client.py` |
| 5 | Gate study (which calibrator reaches the target precision at low label counts) | `experiments/level3_systems.py --gate-study` → `data_processed/experiments/gate/gate_study.md` |
| 6 | Level 3: arms A0–A3, A3-LTR, ablations, upper bound | `closed_loop.py`, `experiments/level3_systems.py` |
| 7 | Report | `experiments/make_report.py` → `docs/STUDY_RESULTS.md` |

## Running it

```bash
source .venv/bin/activate

# Phase 1 foundation
ecommerce-ner cache-records --gold                 # gold ASINs' metadata + embeddings (~10 s)
ecommerce-ner calibrate --model models/ner_gold --calibrator features --gate-z 1.0
ecommerce-ner score-pool --model models/ner_gold   # all 88k titles -> data_processed/pool_scores.npz
ecommerce-ner evaluate --detailed --model models/ner_gold   # primary (snapped) + raw_ents_* F1

# Level 1 (numpy only, minutes to hours)
ecommerce-ner experiment level1-tune --seeds 3 --output data_processed/experiments/level1_v2/tuned.json
ecommerce-ner experiment level1 level1 --tuned data_processed/experiments/level1_v2/tuned.json --seeds 10
ecommerce-ner experiment level1 e1 --seeds 20                 # Figs. 1-3
ecommerce-ner experiment level1 grad-variance --seeds 10
#   E4 on LETOR: --envs e4_letor --letor-dir data_processed/letor --letor-dataset MQ2007 MQ2008
#   NW2 needs a small game: level1 --arms zt_nw2 alg1 cascade_klucb random --envs e1 e2 \
#       --m 6 --precision-n 2 --horizon 20000 --k 1 --ctx-arms random
#   The whole v2 sweep: data_processed/experiments/level1_v2/run.sh

# Level 2 (CPU; ~2-2.5 h of tuning at 6 workers, then the evaluation sweep)
ecommerce-ner experiment level2-tune --tag tune-v2 --tuned-path data_processed/experiments/level2_v2/tuned.json --workers 6
ecommerce-ner experiment level2 --tuned data_processed/experiments/level2_v2/tuned.json --tag tuned-v2 --seeds $(seq 0 19) --workers 6
ecommerce-ner experiment level2 --tag main --seeds 0 1 2 3 4 5                   # untuned defaults
ecommerce-ner experiment level2 --tag main --arms random uncertainty-cluster --replay-ratios 0.8 0.5 0.25
ecommerce-ner experiment level2 --tag budget25 --budgets 25 --rounds 16 --arms random uncertainty-cluster
#   everything for v2: data_processed/experiments/level2_v2/run.sh (run on the cluster, see CLUSTER.md)

# Level 3 (the Judge needs an LLM; see below)
ecommerce-ner experiment level3 --tag sim-v2 --seeds 0 1 2 3 4 5 --a1-sampler badge-kmeanspp \
    --calibrator features --gate-z 1 --max-judge-per-round 150         # SimulatedJudge (harness only)
ecommerce-ner experiment level3 --tag llm-v2 --arms A3 A3-LTR A3-no-synthetic --seeds 0 1 2 3 4 5 \
    --llm-base-url http://127.0.0.1:8090 --llm-model qwen3.5-9b \
    --calibrator features --gate-z 1 --max-judge-per-round 150 --workers 2   # real 9B Judge + synthetic data
python experiments/level3_systems.py --gate-study                  # isotonic vs per-label vs features

# Phase 4
python experiments/phase4_eval.py train      # ext / ctrl_ext / ctrl_gold / full models (seeds 42 43 44)
python experiments/phase4_eval.py eval       # -> data_processed/experiments/phase4/phase4.{json,md}
python experiments/train_transformer.py full           # needs .venv-trf or the cluster job
python experiments/train_transformer.py lowlabel --n 400 --seeds 0

python experiments/make_report.py                  # -> docs/STUDY_RESULTS.md
```

Every runner writes one JSON per (arm, seed) and skips files that already
exist **if the stored config matches the requested protocol**; otherwise it
stops (`ProtocolMismatch`) and asks for a new `--tag`. An interrupted sweep
resumes where it stopped. Each runner pins BLAS/OpenMP to one thread per
worker process, because the parallelism is across runs.

### LLM servers and cluster jobs

All GPU and long CPU jobs run on the ada cluster; read `CLUSTER.md` first (QOS
is 4 GPUs / 40 CPUs in total, compute nodes cannot ssh back to ada, files are
pushed with `sbcast`).

```bash
# Judge / synthetic / full-text gold: Qwen3.5-9B on ONE 2080 Ti
sbatch scripts/llm_gold/serve_llm_1gpu.sbatch                       # PORT=8081 for a second instance
sbcast --jobid=<id> -f /share1/$USER/qwen3.5-9b-ud-q5_k_xl.gguf /ssd_scratch/$USER/qwen3.5-9b-ud-q5_k_xl.gguf
ssh -N -L 8090:<node>:8080 ojas.k@ada      # Judge on :8090; annotation instance on :8091
# gold labelling (title gold only): scripts/llm_gold/serve_llm.sbatch / serve_llm_sbcast.sbatch (35B, 4 GPUs)

# Transformer backbone (1 GPU) and CPU sweeps
sbatch scripts/cluster/train_transformer.sbatch                      # TRF_ARGS env passes extra runner args
sbatch --export=ALL,STUDY_CMD="python experiments/level2_samplers.py --tuned … --workers 14" scripts/cluster/study_cpu.sbatch
```

The compute-job repo bundle lives at `/home2/$USER/pipeline` (code,
`data_processed/gold`, the start models and `tuned.json`); venvs are built on
`/ssd_scratch` per node.

## Protocol as implemented

- **Oracle.** `gold_train` (6,195 LLM-gold titles) is the pool, and the
  simulated annotator returns its gold labels. `GoldOracle` counts corrections
  against gold snapped to the model's tokens. `gold_dev` (499) is used for
  early stopping, the swap gate, calibration and (Level 2 tuning) arm
  selection. `gold_test` (500) and, when present, `gold_test_strat` (600, 15
  categories x 40) are reported only and never sampled. `drop_heldout` keeps
  dev/test items out of every retraining set.
- **Paired design.** Every arm with the same seed shares the seed set (100
  random pool items), the start model (trained once and cached in
  `data_processed/experiments/start_models/`), B, the number of rounds, the
  retraining recipe (`EcommerceNERTrainer.retrain`: fine-tune plus replay, 8
  epochs, lr 5e-4, patience 4) and the evaluation sets.
- **Replay mix.** `replay_ratio` is the *old* share of each retraining mix:
  0.8 (the default everywhere since the audit) means 20/80 new/old, 0.25 means
  75/25 (the earlier default). Replay is drawn from everything labelled before
  the round.
- **Equal-budget tuning.** Every arm with hyperparameters gets a grid of exactly
  G configs (Level 2: G = 4; Level 1: G = 5; config 0 = the arm's default),
  run on separate tuning seeds (Level 2: 100, 101, 102, never the evaluation
  seeds 0-19; Level 1: seed offset 1000, 3 seeds) with the evaluation protocol.
  Level 2 selects on the mean normalised area under the **gold-dev** F1 curve,
  never on gold test; Level 1 on the lowest mean final average regret (or the
  highest NDCG@10 on contextual envs). Arms without a real knob (random,
  uncertainty, badge, badge-kmeanspp, committee, coreset) are listed untuned
  in `tuned.json` with the reason.
- **Seeds.** Level 2 evaluation in v2 uses 20 seeds (0-19); runner defaults
  stay at 6 for quick runs. Level 3 uses 6 seeds.
- **Level 3 gate.** Calibrate on gold dev (half fit / half tune tau, so that the
  Wilson lower bound, `gate_z` = 1 SE, of the held-out precision reaches the
  target, default 0.9) with the `features` calibrator. `--max-judge-per-round`
  (150 in v2) caps Judge calls; the least confident records are judged and
  the overflow is deferred (neither judged nor ingested).
- **Feedback check.** Level 1 wraps every learner in `TopKFeedbackGuard`,
  which raises if a learner is offered more than its own top-k. The LTR pool
  sampler asserts the same when feedback is replayed. Results record
  `feedback_used_per_round`, because some estimators read fewer than k
  relevances.
- **Significance.** `study_stats.paired_wilcoxon` (two-sided, paired by
  seed) with 95% t-intervals. With 5 seeds the smallest attainable
  two-sided p is 0.0625, so the defaults use 6 seeds (smallest p 0.031).
- **Leakage.** The Judge accepts only NER `predictions` and refuses inputs
  carrying `entities`. `curation.assert_no_synthetic` guards evaluation sets,
  and `curate_training_set(eval_texts=…)` drops anything overlapping dev or
  test. The Judge model (Qwen3.5-9B) is a different model from the gold
  annotator (Qwen3.6-35B-A3B), so they share no blind spots by construction.

## Decisions taken where the plan was open

| Open point | What the code does | How to change it |
|---|---|---|
| Primary metric | Reports both: area under F1-vs-labels (≈ F1 gained per label), final F1, macro F1, category F1 std and demand-weighted F1. Primary F1 is on token-snapped gold; raw (unsnapped) F1 is reported beside it | — |
| "Low variance" | F1 std across categories (≥ 10 test docs each) plus std across seeds, as the plan proposes; also on the stratified test set | `evaluate_detailed(min_category_docs=…)` |
| LLM provider | Provider-agnostic `OpenAICompatibleClient`: llama.cpp on ada by default, any OpenAI-compatible API via `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`, with token and cost accounting. Gold: Qwen3.6-35B-A3B (4 GPUs). Judge, synthetic generator and Phase-4 full-text gold since 9 Oct: Qwen3.5-9B UD-Q5_K_XL on one 2080 Ti (~1.06 rec/s warm on titles; mention F1 0.80 vs the 35B title gold, 35B self-agreement 0.92) | `--llm-base-url`, `--llm-model`, `--hosted-api` |
| Gold labelling | The LLM-gold oracle stands in (the plan's fallback for a small gold set). Human agreement tooling is ready, but no human labels exist yet | `agreement-sample` → Studio → `agreement` |
| Demand stand-in | `log1p(rating_number) × category weight`, uniform weights by default | `strata.category_weights(scheme=…)` |
| Spec labels | `TECH_SPEC` is opt-in. Main comparisons use the 5 base labels; Phase 4 trains a 6-label model on `gold_ext` and compares it with 5-label controls on the same texts | `--extended-taxonomy`, `annotate.py --taxonomy extended` |
| Description text | The CSV has none, so inputs come from the Amazon Reviews 2023 metadata (see roadmap). The full-text gold is from the weaker 9B annotator; a 9B re-annotation of the title test set is planned as a same-annotator control | `subset_tools.py add-descriptions` |
| MSLR / LETOR download | MQ2007 and MQ2008 are on disk under `data_processed/letor/`; the loader works on any `Fold*/train.txt`. Features are min-max scaled per query by default | `--letor-dir`, `--letor-normalize` |
| Swap gate set | The production orchestrator gates on gold **test**, as the plan says. The simulations gate on gold **dev**, so the test set stays clean for reporting | `run-cycle --gate-data` |
| Doubt score | Greedy-action confidence of the emitted entity (the beam marginal missed entities the greedy parse emits); `confidence="beam"` restores the old doubt. Calibrators are fitted on the beam marginal `score` | `uncertainty.score_texts(confidence=…)` |
| Calibrator and gate | `features` (span-feature classifier) by default, because 1-D isotonic cannot separate spans the beam score saturates on; tau must clear the target at the Wilson lower bound (z = 1) | `--calibrator`, `--gate-z` |
| Judge budget | Unlimited by default; the runners cap it per round (150 in v2) and defer the rest, least confident first | `--max-judge-per-round`, `triage --max-judge` |
| Retrain replay | 0.8 old share (20/80), from the 30 Sep Level-2 finding (pre-audit; v2 re-checks it) | `--replay-ratio` |
| Judge-confirmed low-confidence spans | Ingested into the KG with `route="judge"`, `judge_verified=True`; `audit_rate` of them are sampled for audit | `TriagePipeline(audit_rate=…)` |
| Level 1 NW2 | Run at m = 6, n = 2 (at m = 20, n = 5 the theory gamma = 1 and it is uniform) | `--m 6 --precision-n 2` |

## Deviations and known limitations

- **Gold is LLM gold.** The title gold is Qwen3.6-35B-A3B, with two passes agreeing at span F1
  0.92. Every F1 here is agreement with that LLM, not with humans. The
  agreement check on 100 human double-labelled items is the gate before
  trusting it. The `gold_full` set is from the 9B model (mention F1 0.80 vs
  the 35B title gold), so a full-text-vs-title gap mixes the input and the annotator
  until the 9B title re-annotation exists.
- **Snapping.** About 9% of gold spans start or end inside an en_core_web_sm
  token and are snapped to token boundaries for training and for the primary
  F1; the raw F1 against the unsnapped gold is lower (`ner_gold`: 0.7818 vs
  0.8428 on gold test).
- **Level 3 needs a real LLM for valid A3 results.** Without
  `--llm-base-url`, the A3 family uses `SimulatedJudge`, which answers from
  gold with a set recall and false-flag rate. That leaks gold by design:
  those runs only test the harness or answer "what if the Judge had recall
  r". Synthetic data is off without an LLM. Results carry `judge_kind`.
  The 9B Judge is weaker than the 35B model that labelled the gold.
- **E1 replication.** The paper does not state the FTPL perturbation
  constant or the flip probability. The code uses ε = 1/√(mK) and a 0.05 flip
  rate. At that constant the regret-vs-K minimum sits at K ≈ 150–200 (the
  gate passes). The k = 5 and k = 10 gains are smaller than the paper's. A
  10× larger constant reproduces the paper's Fig. 2 numbers but moves the
  best K to about 50–100 (`e1_eps3.json`, `e1_eps10.json`).
- **NW2 is practically uniform on the default game.** Zhang & Tewari's
  Algorithm 1 is implemented faithfully, but its theory parameters give gamma
  = 1 unless T > K² log K (K = n·C(m, n)), so it is only informative on a
  small game (m = 6, n = 2 here).
- **Online-LTR pool sampler.** Labels arrive per batch, so a batch of B is
  played as ceil(B/k) LTR rounds that all use the same w. Feedback is
  replayed afterwards, each round with its own t (delayed feedback), with the
  gradient taken at the current w. The theory-default step size (η₀ = 0.01)
  barely moves w in the few hundred rounds of a study; the Level-2 tuning grid
  (`tune_level2.py`; the first G = 4 of its candidate list) covers η₀ ∈ {0.01,
  0.1, 1.0} with the squared surrogate and η₀ = 0.1 with KL (γ₀ = 0.3 sits
  further down the list). The
  `ltr-fast` arm of the 30 Sep run is superseded by that grid.
- **Level-2 tuning budget.** G = 4 configs x 3 tuning seeds per arm is a small
  search, and selection is on gold dev, which is also the early-stopping set.
  A tuned arm's edge over a default arm is therefore an upper estimate.
- **Training noise.** Dropout-seed noise alone moves AUC by about 0.008 and
  final F1 by about 0.012 (see the 30 Sep caveat). v2 uses 20 seeds for Level 2,
  6 for Level 3; differences below about 0.005 AUC need more.
- **Cluster constraints.** `/share1` is over its soft quota after adding the
  6.7 GB 9B model (see `CLUSTER.md`), and the QOS allows 4 GPUs in total, so
  the Judge, the annotation instance and training jobs compete for them.
- **Not done.** The LETOR / MSLR-WEB runs beyond MQ2007/MQ2008 need more data on
  disk. The human double-labelling (100 items) has not been collected. The
  transformer backbone has a runner and a cluster job, but its results are not
  yet part of this study's tables. Full-text gold (`gold_full`) annotation finished (9B; 2,444 records with both passes); the 9B title control covers only 40 test titles.

## Findings from the first full run (30 Sep 2026) — partly superseded

> **Superseded status (9 Oct 2026).** This section is kept as the record of
> the first run, which used the pre-audit code (see "The October audit in one
> place"). Each block below says whether the audit invalidates it. Nothing here
> should be quoted without that status. The v2 sweeps replace it.
>
> The v2 replacements are summarised at the top of this document and reported in `docs/STUDY_REPORT.md` (numbers in `docs/STUDY_RESULTS.md`): Level 1 and Level 2 results are v2, 20 seeds for Level 2; the online-LTR "tied with random" bullet is replaced by "below random".

The full tables are in `docs/STUDY_RESULTS.md`. Unless stated otherwise:
6 seeds, a 100-item seed set, B = 50 × 8 rounds (400 labels), and paired
two-sided Wilcoxon tests. With 6 seeds the smallest attainable p is 0.031,
reached when all 6 seeds agree.

**Foundation** *(stands; calibrators and `ner_gold` metrics are unchanged. The pool-scoring counts used beam doubt, so re-run `score-pool` for the greedy-doubt version.)*

- **Silver-vs-gold gap.** `ner_latest` (silver-trained) scores 0.94 on silver
  test but 0.557 micro / 0.609 macro F1 on gold test. `ner_gold`, trained on
  all 6,195 gold-train titles, scores 0.843 / 0.862. It is also the Level 3
  upper bound (0.843 ± 0.003 over 6 seeds).
- **Calibration** (`ner_gold`, gold dev). ECE falls from 0.173 to 0.015, and
  Brier from 0.180 to 0.117. For 0.90 precision, τ = 0.74, and 80% of
  predicted entities clear the gate.
- **Pool scoring.** All 88,045 titles scored in 6 min: 15.6% have no BRAND and
  2.7% no PRODUCT_TYPE.

**Level 1** *(superseded by the v2 Level-1 sweep, `data_processed/experiments/level1_v2/`; see `docs/STUDY_REPORT.md` section 2. The v2 E1 replication again passes the exit gate (minimum at K = 150). Every Algorithm-2 and LETOR number below predates the `alg2_svm`, `alg2_kl` and `--letor-normalize` fixes.)*

- **Phase 0 exit gate passes.** On E1, Algorithm 1's regret curve is lowest at
  K = 150, statistically tied with K = 200. Regret falls as k goes 1 → 5 → 10.
- **Algorithm 1 is not competitive on stochastic data.** Cascade KL-UCB and
  PBM-UCB reach about 30× lower regret on E1 and about 8× lower on E2. Algorithm 1's strength is its
  adversarial guarantee, and on the E3 environments the adaptive UCB arms beat
  the best fixed ranking anyway.
- **Algorithm 2 on the synthetic contextual environment** trails
  CascadeLinUCB/TS. The practical denominator cuts estimator MSE by 1–3
  orders of magnitude, at the cost of a bias about as large as the gradient.

**Level 2** *(SUPERSEDED where noted. The run used the pre-audit oracle, doubt score and replay default, with untuned arms. The online-LTR bullet is INVALID. The doubt-driven arms (uncertainty, uncertainty-cluster, Neyman, hybrid) used beam doubt. The remaining sampler rankings and the replay-mix result are provisional until the 20-seed v2 run; the replay recommendation was adopted, the default is now 0.8.)*

- **Only faithful BADGE beats random.** k-means++ BADGE improves AUC by
  +0.005 (all 6 seeds). Margin and farthest-point BADGE are tied with random.
- **Every uncertainty-driven arm is significantly worse than random** (−0.009
  to −0.035 AUC): uncertainty, the guide's uncertainty-cluster, hybrid,
  Neyman, committee and core-set. The test set is i.i.d. with the pool, and
  at 100–500 labels, querying hard or outlying titles costs more than it
  teaches (cold-start sampling bias). Uncertainty-cluster does recover a
  third of uncertainty-only's loss.
- **[INVALID after the audit] The online-LTR sampler is tied with random** at both step sizes. With
  about 25 LTR rounds per AL round, w barely moves from its start. (The feedback replay used
  stale scores, so w did not "barely move": it flipped sign every AL round. Re-run in v2.)
- **Replay mix: use more replay.** The guide's 20/80 new/old beats the repo's
  75/25 default. Random goes from 0.751 to 0.766 final F1 (AUC 0.725 →
  0.732), and margin gains similarly. **Recommendation:** change
  `PipelineConfig.replay_ratio` to 0.8.
- **Per-round budget.** At a fixed 400 labels, fewer and larger rounds help
  random (B = 100: 0.760, B = 25: 0.745). Margin beats random only at small B
  (B = 25: +0.006 AUC, p = 0.031).
- **Category variance.** Both BADGE variants lower the std of per-category F1
  against random (−0.014 to −0.017, p = 0.031).

**Level 3** (simulated Judge: recall 0.7, false-flag rate 0.1; no synthetic data) *(SUPERSEDED: the ablation and KG-precision bullets are INVALID after the `kg_spans` fix, and the whole block used the isotonic calibrator without the Wilson bound or a Judge cap. The A3-vs-A0 and category-variance bullets are provisional. Replaced by `sim-v2` and `llm-v2`.)*

- **The gate never opened at a 0.9 target.** With 100–500 labels, raw beam
  confidence saturates at 1.0 for most spans. After calibration, the top
  bucket's precision (≈ 0.75) is just the accuracy, so τ is unreachable and A3
  degenerates into "send everything to the Judge" (tag `sim`).
- **At a 0.75 target the gate opens** (tag `sim-p75`, seeded training). τ is
  about 0.5, about 80% of records are auto-ingested, and the audited
  auto-ingest span precision is 0.73–0.77.
- **No system beats A0 on F1 at equal budget.** All A3 variants are within
  ±0.004 AUC, which is not significant.
- **Every A3 variant does lower category F1 variance.** Against A0 the std
  falls by 0.014–0.021 (all 6 seeds, p = 0.031), and A3-LTR does best
  (0.022 vs 0.043; A3-LTR used the pre-audit LTR ranker, so that ranking is
  unreliable). That is objective 3 (low variance at a fixed budget), met
  here without any F1 cost.
- **[INVALID after the audit] No ablation differs significantly from A3 itself** (unseeded `sim` run,
  |Δ AUC| ≤ 0.007, all p ≥ 0.16). Without prioritisation and without
  stratification, the arms are significantly below A0 (−0.010 and −0.006,
  p = 0.031), but A3 itself is not (−0.005, p = 0.22).

**Caveat: training noise.** Runs before the seeding fix (all of Level 2 and
Level 3 `sim`) trained with unseeded dropout. Two runs with identical inputs
differ by SD 0.008 in AUC and 0.012 in final F1 (A3 vs A3-no-synthetic, which
were identical configs). The comparisons stay unbiased, but effects this
small need about 20 seeds to be settled. `train` and `retrain` are now seeded
(`seed=`, via `spacy.util.fix_random_seed`), so runs reproduce exactly. The
variance across dropout seeds is real and remains.

**Next steps suggested by these results** *(items 1 to 4 are what the v2 sweeps do; 5 is still open)*

1. Run Level 3 with the real LLM Judge
   (`--llm-base-url`, llama.cpp on ada) and synthetic data.
2. Use ≥ 20 seeds for the samplers that are close to each other.
3. Tune the online-LTR step size on separate seeds.
4. Give the confidence gate a less saturated signal, such as per-label
   calibration or spancat scores.
5. Collect the 100 human double labels, which the agreement gate needs.
