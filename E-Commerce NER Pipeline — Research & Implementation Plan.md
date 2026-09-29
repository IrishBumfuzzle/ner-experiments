# E-Commerce NER Pipeline — Research & Implementation Plan

Sep 26, 2026 · @Ojas

## Goals

The project builds an NER pipeline that extracts product attributes from Amazon catalog text to populate a product Knowledge Graph (KG). It improves itself through human-in-the-loop active learning (AL), with secondary LLMs for validation and synthetic data. This plan covers four things: what exists today, the target architecture, the AL strategies to compare, and a study that compares them.

| # | Objective | Success looks like |
| --- | --- | --- |
| 1 | **NER extraction:** brands, technical specs, materials, product categories, compatibility | Entity F1 measured on a human-labelled gold set across titles, features and descriptions |
| 2 | **Self-iterating pipeline:** the model finds its own knowledge gaps and requests targeted feedback | Cycles run on a schedule; a new model is swapped in only when gold F1 improves |
| 3 | **Budget-constrained low-variance sampling** for annotation | For a fixed human budget, higher F1 and lower F1 variance across product categories and seeds than the baselines |
| — | **KG and LLM layer:** triples from extractions; an LLM Judge; synthetic edge cases | Auto-ingested triples meet a precision target; Judge catches NER errors at measured precision and recall |

Three inputs shaped this plan: an AL implementation guide (6 steps), a Judge-gated closed-loop architecture, and Chaudhuri & Tewari's *Online Learning to Rank with Top-k Feedback* (JMLR 2017).

## Current state

The AL framework is built and tested (22/22 tests pass). Measurement is the weak point: there is no gold data, and the model reads titles only. Everything lives in the `ecommerce_ner` package; the corpus is `products.csv` (88,046 products, 768-d embeddings).

| Area | Status | What exists |
| --- | --- | --- |
| NER model | Partial | spaCy NER, 5 labels: BRAND, PRODUCT\_TYPE, COMPATIBLE\_DEVICE, MATERIAL, COLOR\_ATTR |
| Training data | Partial | Regex + brand-column "silver" labels: 955 train / 119 dev / 120 test examples |
| Training | Done | Trainer with early stopping; retraining with a 25% replay buffer; versioned checkpoints |
| AL sampling | Done | 4 strategies behind `--strategy`: hybrid (uncertainty × embedding diversity), BADGE, margin, committee |
| AL cycle | Done | 6-step orchestrator: sample → Studio → convert → retrain → evaluate → swap only if F1 improves |
| Annotation Studio | Done | FastAPI app for annotating, queueing candidates, live prediction and background retraining |
| Online LTR (top-k) | Started, uncommitted | `online_ltr.py`: both of the paper's algorithms plus baselines; 11 of 12 tests pass |
| KG | Not started | No relation extraction, normalisation or graph output |
| LLM Judge / synthetic data | Not started | No LLM integration |
| Low-variance budget sampling | Not started | The budget is a plain item count; no cost model, stratification or variance measurement |

**Gaps that block a credible study:**

1. The reported F1 of 0.94 is silver vs. silver, so it only shows how well the model copies the regexes. There is one human annotation and no gold set.
2. Only titles are used. `ProductRecord.full_text` (title + features + description) is never called.
3. The labels have no technical specs, and compatibility covers device names only.
4. Confidence scores are a beam-search heuristic, not calibrated probabilities. Confidence gating and uncertainty sampling both depend on them.
5. The strategy comparison script compares selected sets and wall time for one seed. It never retrains, so it cannot say which strategy improves the model.
6. The model-swap gate uses the silver dev set.
7. The online LTR learning test fails (KL surrogate on toy data). It must be fixed before that algorithm is compared.

## The AL implementation guide vs. the repo

The repo already has a loop shaped like the guide's 6 steps (`active_learning.py`), but three steps deviate in ways that matter. The guide's sampler (step 2) should become its own strategy, not replace hybrid, so the study can compare the two.

| Guide step | What the guide says | What the repo does | Action |
| --- | --- | --- | --- |
| 1. Uncertainty | Score the unlabelled pool; keep the top N (e.g. 10,000) most uncertain. Use entity scores (spancat) or a heuristic: entity/token ratio, missing mandatory BRAND or category | Heuristic: 0.6 × coverage gap + 0.4 × low beam confidence; 0.95 if no entities. Scores only a pre-selected pool, not the full corpus | Add a missing-mandatory-entity flag. Add a batch job that scores the full 88k pool and caches the scores. Calibrate confidence (or add spancat) |
| 2. Diversity | K-Means++ on the 768-d embeddings of the top N; K = budget (e.g. 500); pick the item nearest each centroid | **Reversed order:** clusters the whole store first (3× budget), then scores uncertainty. "Diversity" = 1 − cosine to the global centroid (outlierness), mixed 0.6/0.4 with uncertainty | Implement the guide's order as a new `uncertainty-cluster` strategy (this is Zhdanov's 2019 diverse mini-batch AL). Keep hybrid as a baseline |
| 3. Studio routing | Pre-annotated JSON POSTed to the Studio; annotators correct and approve | Done: queue JSON + `POST /api/candidates/refresh`; Studio shows predictions as suggested spans | None |
| 4. DocBin conversion | Export approved annotations; `doc.set_ents` → `DocBin` | Done: `annotations_to_docbin()`, with contract → expand span alignment | Filter to `approved`/`corrected` only; log dropped spans |
| 5. Replay retraining | Mix 20% new with 80% original gold data; `spacy train` | Custom trainer. Replay is 25% of the mix (**75% new / 25% old**), drawn from **silver** data | Make the mix a study variable (20/80, 50/50, 75/25). Replay from gold once it exists. The custom trainer is fine in place of `spacy train` |
| 6. Evaluate, swap, iterate | Static held-out test; swap if metrics improve; Airflow or background worker restarts the cycle | Swap gate exists but scores on silver; each cycle is started by hand | Gate on the gold test set, with per-label F1. Add a scheduler (cron or background worker) with stopping criteria |

**A correction to the guide:** step 2 says it approximates BADGE, but BADGE (Ash et al., ICLR 2020) clusters loss-gradient embeddings with k-means++ seeding, not raw text embeddings. Our `badge` strategy uses gradient embeddings but picks the point farthest from each K-Means centroid. The study should add a faithful k-means++ variant beside it. The `al_strategies.py` docstring also credits BADGE to Sener & Savarese; that is the Core-set paper.

## Target architecture: Judge-gated closed loop

The target system sends only uncertain extractions to an LLM Judge, and only NER–Judge disagreements to humans. Humans label a fixed budget chosen to keep F1 variance low across categories. About half the stages build on existing code.

&#91;embedded content: Judge-gated closed loop · 5 stages\]

Confident extractions go straight into the KG. Everything a human verifies, plus validated synthetic data, flows back into retraining.

| Stage | Architecture spec | Exists today | To build |
| --- | --- | --- | --- |
| 1. Ingest + prioritise | Catalog text (e.g. detail-page specs) + demand signals; process high search volume or important categories first | CSV streaming loader | Demand stand-in, because `products.csv` has no search volume: `rating_number` × category weight. Use features and description text, not titles alone |
| 2. NER + KG | NER finds brands, materials, specs, compatibility; confident extractions bypass review into the KG | NER (5 labels, titles only) | Spec and category labels. Calibrated confidence with threshold τ tuned on gold dev. Relation extraction, normalisation, triple output (JSONL, then NetworkX or Neo4j) |
| 3. LLM Judge | Checks low-confidence spans against source text and catalog context; flags hallucinations; generates synthetic edge cases for gaps | Nothing | Judge prompts with a structured per-span verdict. Synthetic generator aimed at rare labels, with dedupe, validation and provenance tags |
| 4. Triage + sampling | NER–Judge disagreements form the review pool; a low-variance sampler picks within a fixed budget; humans resolve | 4 samplers + Studio | Disagreement pool; Neyman-stratified sampler (below); Studio shows the Judge's verdict beside the NER spans |
| 5. Retraining | Human-verified + validated synthetic data → augmented set → retrain | Replay retraining, swap gate | Curation: dedupe, cap on synthetic share, provenance. Swap gated on gold F1. Scheduler |

**Low-variance sampling, made precise.** Split the round's budget B across product categories h with Neyman allocation. Nₕ is the category's pool size; Sₕ is the spread of model error (or uncertainty) within it:

```latex
n_h = B \cdot \frac{N_h S_h}{\sum_g N_g S_g}, \qquad n_h \ge 1
```

For a fixed budget, this allocation minimises the variance of the estimated overall error rate. Within each category, items are then chosen by uncertainty or by the `uncertainty-cluster` strategy.

**Open point:** the architecture doesn't say where low-confidence extractions go when the Judge confirms them. The plan assumes they're ingested with a `judge_verified` flag, and a sample is audited.

## Online learning to rank with top-k feedback

Chaudhuri & Tewari's algorithms learn a ranking when only the relevances of the top k ranked items are revealed each round. That fits annotation directly: the learner ranks the pool, the annotator labels only the top k (the round's budget), and relevance is how much each label taught the model. Both algorithms reach O(T^{2/3}) regret, compared with O(T^{1/2}) under full feedback.

|  | Algorithm 1 (non-contextual) | Algorithm 2 (contextual) |
| --- | --- | --- |
| Items | A fixed set of m items | A new list each round, as a feature matrix X (m × d) |
| Method | Time is split into K blocks. In each block, ceil(m/k) random rounds show one "cell" of k items on top; their relevances give an unbiased estimate of the block's average (Lemma 7). The estimates feed Follow-The-Perturbed-Leader (FTPL), which ranks by sorting | Online gradient descent on a linear scorer w. With probability γ a random list is shown, otherwise argsort(Xw). An unbiased gradient estimate is built from the top-k feedback, and w is projected onto a ball of radius U |
| Losses / surrogates | SumLoss, PairwiseLoss, DCG, Precision@n. No sub-linear regret exists for NDCG, AP or AUC with top-1 feedback | Squared (k=1), un-normalised ListNet/KL (k=1), RankSVM hinge (k=2), SmoothDCG (k=1; non-convex, no guarantee) |
| Paper's settings | m=20, T=10,000, K≈200, DCG | η = 0.01/t^{2/3}, γ = 0.1/t^{1/3}, SmoothDCG ε = 0.01. Denominator γ instead of γ/m on a top-item mismatch, which trades bias for lower variance |
| Use in this project | Stage 1: choose which **categories** to spend budget on, using the error rate found in the top-k categories | Stage 4: rank pool items by learned features (confidence, coverage, entity counts, embedding components); relevance = corrections made per item |

**Status:** `ecommerce_ner/online_ltr.py` implements both algorithms, the four surrogates, and the paper's baselines (full-information FTPL, online ListNet, random). It is uncommitted. `tests/test_online_ltr.py` passes 11 of 12: all gradient estimators are exactly unbiased (checked by enumeration), and so is Lemma 7 (Monte Carlo). The failing test checks that the KL surrogate learns on toy data; it scored no better than random, and the cause hasn't been diagnosed yet.

## Comparison study

The study compares at three levels, from narrowest to widest. Level 1 checks that the online LTR implementation matches the paper. Level 2 compares AL samplers inside the current loop. Level 3 compares whole systems at equal human budget.

### Level 1: online LTR against ranking algorithms

Every learner gets exactly the top-k relevances per round.

| Setting | Arms | Environments |
| --- | --- | --- |
| Non-contextual | Algorithm 1 (FTPL); full-information FTPL (best case); random (worst case); ε-greedy with top-k; CascadeUCB1 / CascadeKL-UCB; PBM-UCB; TopRank; Ranked Bandits (Exp3); Zhang & Tewari (2023) once read | E1: paper replication (sweep K and k). E2: stochastic relevances. E3: adversarial, with preferences that switch or drift |
| Contextual | Algorithm 2 × 4 surrogates; online ListNet (full feedback); random; CascadeLinUCB / CascadeLinTS; linear ε-greedy; DBGD; PDGD (clicks simulated from the same top-k) | E4: LETOR 4.0 (MQ2007/2008), then MSLR-WEB10K; a synthetic linear model |

### Level 2: AL samplers in the current loop

The same start model, budget per round, number of rounds, retraining recipe and gold test set for every arm.

| Sampler | Idea | Status |
| --- | --- | --- |
| Random | Lower bound | Trivial |
| Uncertainty only | Top-B by the doubt score (guide step 1) | Easy: hybrid with its diversity weight set to 0 |
| Hybrid | Uncertainty × distance from the global centroid | Exists |
| Uncertainty-cluster (guide) | Top-N uncertain → K-Means++ with K = B → item nearest each centroid (Zhdanov 2019) | To build |
| BADGE | Gradient embeddings; the current version picks the item farthest from each centroid | Exists; add a faithful k-means++ variant |
| Margin | Beam top-1 / top-2 gap | Exists |
| Committee | Entity disagreement between two checkpoints | Exists |
| Core-set | Greedy k-center on embeddings (Sener & Savarese 2018) | To build (small) |
| Neyman-stratified | Category budgets by Neyman allocation, uncertainty within each | To build |
| Online LTR (Algorithm 2) | Learns which item features predict useful labels, from top-k feedback | Algorithm done; pool wrapper to build |

The study also varies the replay mix (20/80, 50/50, 75/25 new/old) and the per-round budget B.

### Level 3: whole systems

| Arm | Description |
| --- | --- |
| A0 | Random sampling + retraining |
| A1 | Current pipeline with its best Level-2 sampler |
| A2 | Current pipeline with online LTR as the sampler |
| A3 | Full Judge-gated architecture with the Neyman sampler |
| A3-LTR | A3 with online LTR in stage 4 (and optionally Algorithm 1 over categories in stage 1) |
| A3 ablations | Remove one at a time: Judge, synthetic data, stratification, prioritisation, confidence bypass |
| Upper bound | Every item in the pool labelled |

### Metrics

- **NER:** entity-level micro and macro F1 on the gold test set, per label and per category. F1 against human labels spent, and the area under that curve.
- **Variance:** std of F1 across categories and across at least 5 seeds (10 for Level 1). For Level 1, also the empirical variance of each gradient estimator, exact vs. practical denominator.
- **Demand-weighted F1:** F1 weighted by the demand stand-in, since stage 1 optimises for it.
- **Ranking (Level 1):** cumulative regret under DCG, SumLoss and Precision@n; average NDCG@10 of the lists shown.
- **KG:** precision of auto-ingested triples from an audited sample; triple count; hallucination rate.
- **Judge:** precision and recall at catching NER errors, against gold.
- **Cost:** human labels, LLM tokens and dollars, wall time. Level 3 is reported at equal human budget and at equal total cost.

### Protocol

- **Simulated annotator:** a gold-labelled pool plays the human, so many seeds are affordable. The gold test set is kept separate and never sampled.
- **Leakage:** synthetic data never enters evaluation, and the Judge never sees gold labels.
- **Tuning:** each arm gets the same tuning budget on separate seeds; results are reported at both theory-default and tuned settings.
- **Feedback check:** a wrapper asserts that no learner sees more than its top-k relevances.
- **Significance:** paired Wilcoxon tests across seeds, with 95% confidence intervals.

## Roadmap

The gold set and simulation harness come first, because every later comparison is scored on them. Phase 3 needs no gold data, so it runs in parallel with Phases 1 and 2. No dates are set yet; they depend on how much annotator time is available.

| Phase | Deliverables | Exit gate | Depends on |
| --- | --- | --- | --- |
| 0. Validate online LTR | Fix the KL learning test; commit `online_ltr.py`; replicate the paper's Figs. 1–3 (E1) | Regret falls fastest near the paper's K≈200, and falls further as k grows from 1 to 5 to 10 | — |
| 1. Foundation | Gold test set (\~300) and gold pool (\~1,000), titles + descriptions. Annotation guidelines, with agreement measured on 100 double-labelled items. Simulation harness. Batch scoring of the 88k pool. Confidence calibration. Category strata. Swap gate on gold | Agreement meets the agreed threshold; harness reproduces a random-sampling learning curve | — |
| 2. Samplers + Level 2 | `uncertainty-cluster`, faithful BADGE, Core-set, Neyman-stratified, online-LTR pool wrapper; missing-mandatory-entity flag; replay-mix sweep | All arms run through the harness over at least 5 seeds with confidence intervals | 1 |
| 3. Level 1 benchmark | `ranking_bandits.py` (cascade, PBM, TopRank, ranked bandits, ε-greedy, CascadeLin\*, DBGD, PDGD); environments E2–E4; runner writing JSON | Every arm runs on E1–E4 with at least 10 seeds | 0 |
| 4. Extraction scope | Features and description text; spec and category labels (taxonomy + regex banks); optional transformer backbone | Gold F1 reported for the new labels | 1 |
| 5. Architecture components | Priority scorer; confidence gate; KG triples (relations, normalisation); LLM Judge; synthetic generator; disagreement pool; curation; scheduler | Judge precision and recall measured on gold; audited KG precision reported | 1, 4 |
| 6. Level 3 benchmark | Arms A0–A3, A3-LTR and the ablations, over seeds and budgets | Equal-budget and equal-cost results with significance tests | 2, 5 |
| 7. Report | Learning curves, category-variance tables, cost tables, ablations; shareable write-up | — | 3, 6 |

## Open decisions and risks

Five decisions shape the work. The largest risk is the cost of gold labels, which every comparison depends on.

**Decisions**

- [ ] **Primary success metric:** F1 gained per human label (recommended), or regret and NDCG?
- [ ] **Meaning of "low-variance":** this plan defines it as low F1 variance across categories (Neyman allocation) plus stability across seeds. Confirm, or name another definition.
- [ ] **LLM for the Judge and synthetic data:** which provider, and what budget? A cheap model for judging and a stronger one for generation is the usual split.
- [ ] **Gold labelling capacity:** who annotates, and how many hours? This sets the size of the gold pool and test set.
- [ ] **Scope choices:** is `rating_number` × category weight an acceptable demand stand-in? Add spec labels before Level 3, or compare on the current 5 labels first? OK to download MSLR-WEB10K (\~1 GB), or stay with LETOR plus synthetic data?

**Risks**

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Gold set too small | Wide confidence intervals; can't separate samplers | Size the pool from a power estimate after a pilot; fall back to an LLM-labelled oracle pool, with a different model as Judge |
| Uncalibrated confidence | The confidence gate lets errors into the KG or sends too much to the Judge | Calibrate on gold dev; tune τ for a target KG precision |
| Judge shares NER blind spots | Disagreement misses systematic errors | Audit a random sample of Judge-approved spans each round |
| Synthetic data drift | The model learns LLM phrasing rather than catalog phrasing | Cap the synthetic share; tag provenance; ablate it |
| Online LTR estimator variance | Division by small probabilities makes updates noisy | Compare the exact and practical denominators; RankSVM with top-2 has lower variance |
| Bandit baselines assume stable relevances | An unfair comparison if only stationary data is used | Report stochastic and adversarial environments separately |

## References

**Read for this plan**

- Chaudhuri & Tewari, [Online Learning to Rank with Top-k Feedback](https://jmlr.org/papers/volume18/16-285/16-285.pdf), JMLR 18 (2017). Source for Algorithms 1–2, the surrogates, regret results and experimental settings.
- [On the Minimax Regret in Online Ranking with Top-k Feedback](https://arxiv.org/abs/2309.02425) (2023). Title seen only; read it before Level 1.
- Internal inputs: the 6-step AL implementation guide, the Judge-gated architecture brief, `AGENTS.md`, and a repo audit on 2026-09-26.

**Baselines cited from memory (verify before writing up)**

- Ash et al., BADGE, ICLR 2020 · Sener & Savarese, Core-set, ICLR 2018 · Zhdanov, Diverse mini-batch AL, 2019
- Kveton et al., Cascading bandits, 2015 · Lagrée et al., PBM-UCB, 2016 · Lattimore et al., TopRank, 2018 · Radlinski et al., Ranked bandits, 2008 · Zong et al., CascadeLinUCB/TS, 2016
- Yue & Joachims, DBGD, 2009 · Oosterhuis & de Rijke, PDGD, 2018 · Cao et al., ListNet, 2007
