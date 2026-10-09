# Final report: active learning and a Judge-gated loop for e-commerce NER

Status 9 Oct 2026, written for the supervisor / research team. Every number comes from a result file on disk;
the full generated tables are in `docs/STUDY_RESULTS.md` (regenerate with `experiments/make_report.py`),
the protocol and decisions in `docs/STUDY.md`. All experiments are after the October audit fixes ("v2").

## Read this first: what the numbers are and are not

- **All gold is LLM gold.** Qwen3.6-35B-A3B labelled two passes per title (span F1 0.92 between passes). Every F1 below is
  agreement with that LLM, not with humans. **No human labels exist yet; the 100-item human agreement check is outstanding.**
- **The October audit (31 confirmed findings, all fixed) invalidated the 30 Sep LTR conclusion and the no-bypass
  ablation** (details in `docs/STUDY.md`). Everything here is v2, run after the fixes.
- **Level 3 with the real LLM Judge (`llm-v2`) is invalid beyond rounds 1-2** (network/VPN outage, section 4). Only its
  round-1 / error-free round-2 Judge and KG numbers are reported; its final F1 is not reported as a real-Judge result.
- **The transformer backbone was not run** (section 8).
- The Judge and the synthetic-data generator are a 1-GPU Qwen3.5-9B, not the 4-GPU 35B that labelled the gold
  (9B mention F1 0.80 against the 35B gold; `docs/STUDY.md`, decisions table).

## 1. Summary of findings

Metric conventions: "AUC" = normalised area under the gold-test micro-F1-vs-labels curve (100 seed labels + 8 rounds of 50, 500 labels at the
end); "Δ" = paired difference by seed with a 95% t-interval and a two-sided paired Wilcoxon p. With 6 seeds the smallest
attainable p is 0.031; with 20 seeds it is about 2e-6 (printed below as p < 0.001).

**Objective 1, NER extraction (5 labels, titles).**
`ner_gold` (6,195 gold titles) reaches **0.843 micro F1 / 0.862 macro** on gold test (0.782 against the unsnapped LLM spans;
snapping alters 9.1% of gold spans) and **0.750 [0.736, 0.763]** on the 600-title category-stratified set. The silver-label
model (`ner_latest`) that looked like 0.94 F1 scores 0.557 and 0.381 on those sets (`STUDY_RESULTS.md`, foundation and
strat sections). A 6th label, TECH_SPEC, is learnable (F1 0.832, 542 test spans) at no measurable cost to the base labels
(section 6). Description text helps only against a 9B annotator and cannot be separated from annotator effects (section 6).

**Objective 2, self-iterating pipeline.** The loop (calibrated gate -> Judge -> review pool -> retrain -> dev-gated model swap)
runs end to end for 8 rounds x 6 seeds in Level 3 with a simulated Judge. No result here evaluates the scheduler itself.

**Objective 3, budget-constrained, low-variance sampling (Level 2, 20 seeds, 500 labels, replay 0.8).**
- Random sampling: AUC 0.7292 +/- 0.0024, final F1 0.7635 +/- 0.0019. Training on all 6,195 titles gives 0.843.
- **Only the BADGE family and margin beat random**: BADGE (farthest-point variant) **+0.0058 +/- 0.0020 AUC** (p < 0.001),
  faithful k-means++ BADGE +0.0042 +/- 0.0022 (p = 0.002), margin with default beam +0.0033 +/- 0.0020 (p = 0.008); the tuned
  margin (beam 2) +0.0021 +/- 0.0021 (p = 0.073, not significant). The two BADGE variants do not differ
  (+0.0016 +/- 0.0024, p = 0.198).
- **Every uncertainty-, diversity- or density-driven sampler is at or below random**: uncertainty -0.0277, core-set -0.0327,
  committee -0.0211, hybrid -0.0077, tuned Neyman -0.0061, tuned uncertainty-cluster -0.0024 (p = 0.040).
- **Online LTR (11 of 20 seeds) is below random**: -0.0043 +/- 0.0032 AUC, -0.0086 +/- 0.0071 final F1, both p = 0.024, paired on
  its 11 seeds. This replaces the invalid 30 Sep "tied with random" result.
- **Lower variance across categories** (std of per-category F1 on the stratified set, random 0.0952): BADGE -0.0068, k-means++
  BADGE -0.0051, uncertainty-cluster -0.0088 (tuned) / -0.0113 (default), committee -0.0192. Only BADGE and margin get the lower variance
  together with an AUC gain; uncertainty-cluster and committee buy it with AUC losses (-0.0024 / -0.0211).
- **Whole system (Level 3, simulated Judge, 6 seeds): no system beats the simple sampler.** A3 vs A0 (random): AUC +0.0011 +/- 0.0049
  (p = 0.69), final F1 +0.0044 +/- 0.0065 (p = 0.41); A3 vs A1 (k-means++ BADGE alone): AUC -0.0008 +/- 0.0047 (p = 0.69).
  A3 lowers category variance vs A0 on the stratified set (-0.0104 +/- 0.0078, p = 0.031), but so does A1 (-0.0088, p = 0.031).

**KG / LLM layer.**
- Gate: a span-feature calibrator ("features") reaches the 0.90 precision target on held-out gold test for 6 of 7 models (test precision
  0.893-0.929); isotonic and per-label calibrators find a threshold for only 1/7 and 2/7 models at the Wilson bound (section 5).
- Real 9B Judge, round 1 only (18 runs, no Judge errors): error detection **P 0.730, R 0.766 (F1 0.748)**; KG auto-ingest precision
  **0.965** (target 0.90, about 110 spans per run); Judge-verified KG precision 0.824 (370 spans pooled, small n).

**Level 1 (online LTR with top-k feedback vs bandits).** The paper's Algorithm 1 is not competitive with cascade / PBM UCB bandits
on stochastic data (about 25x higher regret at k = 1 and 58x at k = 5 than the best bandit on E1), and Algorithm 2 trails the contextual bandits on a synthetic and two
LETOR benchmarks (section 2).

## 2. Level 1: online learning to rank vs ranking bandits

Source: `data_processed/experiments/level1_v2/{tuned,level1,level1_nw2_m6,e1,grad_variance}.json`. 10 seeds, horizon 10,000, m = 20
(NW2: m = 6, n = 2, horizon 20,000), arms tuned with an equal budget of 5 configs on separate seeds (3 tuning seeds). Values are
final cumulative DCG regret, mean +/- SD over seeds (Level 1 reports SDs and no paired tests; the gaps below are many SDs wide).
Negative regret on E3 means beating the best *fixed* ranking, which is possible when the environment drifts.

| Env, k | Online LTR (best of Alg. 1 / Alg. 2) | Best bandit | Full-info baseline | Random |
|---|---|---|---|---|
| E1, k=1 | Alg. 1: 1654.9 +/- 18.7 | PBM-UCB 65.2 +/- 30.1 | FTPL 42.9 +/- 6.2 | 10746.4 |
| E1, k=5 | Alg. 1: 1870.6 +/- 40.2 | PBM-UCB 32.4 +/- 4.0 | 42.9 +/- 6.2 | 10746.4 |
| E2, k=1 | Alg. 1: 1482.6 +/- 124.9 | PBM-UCB 368.7 +/- 148.6 | 35.9 +/- 3.0 | 8230.1 |
| E3 drift, k=1 | Alg. 1: 861.7 +/- 262.1 | Cascade-UCB1 -1865.5 +/- 222.2 | 40.3 +/- 3.2 | 4454.8 |
| E3 switch, k=1 | Alg. 1: 834.3 +/- 225.4 | Cascade-UCB1 -2907.5 +/- 746.3 | 42.0 +/- 8.1 | 4481.9 |
| E4 synthetic, k=1 | Alg. 2 (squared): 1342.8 +/- 481.1 | CascadeLinUCB 252.2 +/- 59.2 | ListNet 187.9 +/- 31.8 | 21501.2 |
| E4 synthetic, k=5 | Alg. 2 (SVM, top-2): 518.1 +/- 109.1 | CascadeLinUCB 187.4 +/- 30.4 | 187.9 +/- 31.8 | 21501.2 |
| LETOR MQ2007, k=1 | Alg. 2 (squared): 19826.2 +/- 343.2 | CascadeLinUCB 16316.9 +/- 293.7 | ListNet 15209.2 +/- 159.4 | 22326.2 |
| LETOR MQ2007, k=5 | Alg. 2 (SVM): 16705.0 +/- 287.7 | CascadeLinUCB 15953.0 +/- 176.2 | 15209.2 | 22326.2 |
| LETOR MQ2008, k=1 | Alg. 2 (squared): 10503.8 +/- 174.0 | CascadeLinTS 8904.5 +/- 100.3 | ListNet 8246.4 +/- 143.3 | 14450.4 |
| LETOR MQ2008, k=5 | Alg. 2 (SVM): 8830.4 +/- 293.8 | PDGD 8185.2 +/- 105.7 | 8246.4 | 14450.4 |

- **Alg. 1 (the paper's top-k FTPL) learns but is far from the bandits** on stochastic E1/E2 and does not track drift (E3), where the UCB
  arms beat the best fixed ranking. Its strength is the adversarial guarantee, which these environments do not test.
- **Alg. 2 on LETOR closes part of the gap to random**: on MQ2007 (squared, k=1) about 35% of the random-to-full-information gap versus
  84% for CascadeLinUCB; on MQ2008 about 64% versus 89% for CascadeLinTS (derived from the table). The KL surrogate is *worse than random* on both
  LETOR sets (26101.7 vs 22326.2; 18008.3 vs 14450.4) and the smooth-DCG surrogate is unstable on E4 synthetic (3702.6 +/- 4101.1).
  Alg. 2 reads only the top-1 (squared, KL, smooth DCG) or top-2 (SVM) of the k revealed values (`feedback_used_per_round`), so its
  squared / KL / smooth-DCG rows are identical at k = 1 and k = 5; SVM (top-2) runs only at k = 5.
- **NeighborhoodWatch2 at m = 6, n = 2** (E1 / E2, 10 seeds): CascadeKL-UCB 28.2 / 84.2, Alg. 1 365.7 / 909.6, NW2 1296.5 +/- 72.6 / 2415.8 +/- 396.1,
  random 3526.0 / 4230.8. NW2 beats random and trails Alg. 1.
- **E1 replication of Chaudhuri & Tewari** (`e1.json`, 20 seeds, SD shown): the regret-vs-K minimum is at K = 150 (AUC of average regret 0.466 +/- 0.008), tied with
  K = 200 (0.468 +/- 0.007), so the exit gate passes. Final average regret falls with k (K = 200): 0.278, 0.183, 0.158 for k = 1, 5, 10 (paper
  0.277, 0.087, 0.057), full-information FTPL 0.019 (paper 0.037). The k = 5 and 10 gains are smaller than the paper's (known; `STUDY.md`).
- **Gradient estimators** (`grad_variance.json`): the practical denominator cuts the estimator MSE to 0.0006-0.021 of the exact one, at the
  price of a bias about as large as the true gradient (e.g. KL, t = 10,000: bias 16.55 vs gradient norm 12.2).

## 3. Level 2: active-learning samplers with the simulated annotator

Source: `data_processed/experiments/level2/tuned-v2/` (+ `level2_v2/tuned.json`). Pool = 6,195 gold-train titles, 100 random seed items,
8 rounds x B = 50, replay 0.8 (old share), 20 seeds (0-19), eval on gold test and the 600-title stratified set.
There are 11 sampler strategies; the 5 with hyperparameters (ltr, uncertainty-cluster, hybrid, margin, neyman) appear tuned and as
`-default` (config 0), giving 15 arms. Tuning: 4 configs x 3 separate seeds (100-102), selected on gold dev, never on test.

| Arm | Seeds | AUC F1 (95% CI) | Δ AUC vs random (95% CI, p) | Final F1 | Δ strat. category F1 std vs random (p) |
|---|---|---|---|---|---|
| badge | 20 | 0.7350 +/- 0.0023 | +0.0058 +/- 0.0020 (<0.001) | 0.7700 | -0.0068 (0.003) |
| badge-kmeanspp | 20 | 0.7334 +/- 0.0026 | +0.0042 +/- 0.0022 (0.002) | 0.7697 | -0.0051 (0.011) |
| margin-default | 20 | 0.7326 +/- 0.0029 | +0.0033 +/- 0.0020 (0.008) | 0.7662 | -0.0031 (0.097) |
| margin (tuned) | 20 | 0.7313 +/- 0.0027 | +0.0021 +/- 0.0021 (0.073) | 0.7679 | -0.0016 (0.167) |
| random | 20 | 0.7292 +/- 0.0024 | reference | 0.7635 | reference (abs. 0.0952) |
| uncertainty-cluster (tuned) | 20 | 0.7268 +/- 0.0020 | -0.0024 +/- 0.0020 (0.040) | 0.7609 | -0.0088 (<0.001) |
| ltr | **11** | 0.7254 +/- 0.0059 | -0.0043 +/- 0.0032 (0.024), vs random on the same 11 seeds | 0.7545 | +0.0078 (0.123) |
| neyman (tuned) | 20 | 0.7231 +/- 0.0023 | -0.0061 +/- 0.0021 (<0.001) | 0.7550 | -0.0090 (<0.001) |
| uncertainty-cluster-default | 20 | 0.7231 +/- 0.0023 | -0.0061 +/- 0.0020 (<0.001) | 0.7557 | -0.0113 (<0.001) |
| hybrid-default | 20 | 0.7227 +/- 0.0023 | -0.0065 +/- 0.0021 (<0.001) | 0.7542 | -0.0076 (0.001) |
| hybrid (tuned) | 20 | 0.7215 +/- 0.0030 | -0.0077 +/- 0.0021 (<0.001) | 0.7526 | -0.0085 (<0.001) |
| committee | 20 | 0.7081 +/- 0.0035 | -0.0211 +/- 0.0023 (<0.001) | 0.7410 | -0.0192 (<0.001) |
| neyman-default | 20 | 0.7037 +/- 0.0030 | -0.0255 +/- 0.0019 (<0.001) | 0.7352 | -0.0152 (<0.001) |
| uncertainty | 20 | 0.7015 +/- 0.0035 | -0.0277 +/- 0.0022 (<0.001) | 0.7333 | -0.0156 (<0.001) |
| coreset | 20 | 0.6965 +/- 0.0035 | -0.0327 +/- 0.0021 (<0.001) | 0.7302 | -0.0198 (<0.001) |

**The `ltr` arm has only 11 of 20 seeds (0-7, 9, 10, 13) because the cluster run was stopped.** On those 11 seeds random has AUC 0.7297, so the
comparison above is paired on 11 pairs, not 20. On the same 11 seeds ltr is not distinguishable from uncertainty-cluster (AUC -0.0021 +/- 0.0040,
p = 0.21) or hybrid (+0.0020 +/- 0.0031, p = 0.24), and it has a *higher* stratified category variance than uncertainty-cluster (+0.0163 +/- 0.0075, p = 0.002).
The tuning grid picked the theory-default step size (eta0 = 0.01, squared surrogate; config 0) for ltr.

**Tuning (paired, tuned minus default, 20 seeds).** Tuned neyman +0.0194 +/- 0.0024 AUC (p < 0.001; the grid chose uncertainty-cluster
as within-stratum scorer), tuned uncertainty-cluster +0.0037 +/- 0.0016 (p < 0.001; top_factor 40), tuned margin -0.0013 +/- 0.0015 (p = 0.17; beam 2),
tuned hybrid -0.0012 +/- 0.0024 (p = 0.31). Tuning on gold dev with 3 seeds helped two arms and did not transfer for margin and hybrid, and it
never lifted a doubt-driven arm above random. A tuned arm's edge over a default arm is an upper estimate (selection set = early-stopping set).

**Macro F1 on the stratified set** (random 0.6654): BADGE +0.0209 +/- 0.0033, k-means++ BADGE +0.0116 +/- 0.0055, uncertainty-cluster (tuned) +0.0102 +/- 0.0028,
margin +0.0079 +/- 0.0048 (all p <= 0.002); uncertainty -0.0087, core-set -0.0102 (p < 0.001); hybrid and committee about 0.

**Reading.** The test pool is i.i.d. with the training pool, and at 100-500 labels querying the most uncertain or outlying titles costs more than
it teaches; the arms that sample for coverage (BADGE) win, those that chase doubt lose. The 30 Sep replay-mix (0.8 old share) and per-round-budget results
were not re-run in v2; replay 0.8 is fixed throughout, and the 30 Sep numbers are pre-audit and provisional.

## 4. Level 3: whole systems at equal human budget

Arms: A0 random; A1 k-means++ BADGE; A2 online LTR; A3 = calibrated gate -> Judge -> Neyman-stratified review pool -> retrain (+ synthetic data);
A3-LTR; ablations; upper bound. 6 seeds (0-5), 100 seed + 400 human labels, gate target precision 0.9 (features calibrator, Wilson z = 1), at most 150 Judge
calls per round of 600 ingested records.

### 4a. Simulated Judge (`sim-v2`; harness only, the Judge sees gold, recall 0.7 / false-flag 0.1)

| Arm | AUC F1 | Δ AUC vs A0 (p) | Final F1 | Δ strat. cat. F1 std vs A0 (p) |
|---|---|---|---|---|
| A1 (BADGE-kmeans++) | 0.7340 +/- 0.0062 | +0.0019 +/- 0.0047 (0.312) | 0.7698 | -0.0088 (0.031) |
| A3-LTR | 0.7334 +/- 0.0054 | +0.0012 +/- 0.0061 (0.562) | 0.7658 | -0.0099 (0.062) |
| A3 | 0.7332 +/- 0.0031 | +0.0011 +/- 0.0049 (0.688) | 0.7664 | -0.0104 (0.031) |
| A0 | 0.7321 +/- 0.0045 | reference | 0.7620 | reference (abs. 0.0968) |
| A3-no-judge | 0.7298 +/- 0.0036 | -0.0023 +/- 0.0052 (0.438) | 0.7597 | -0.0044 (0.219) |
| A3-no-stratification | 0.7291 +/- 0.0028 | -0.0030 +/- 0.0045 (0.156) | 0.7613 | -0.0114 (0.031) |
| A3-no-prioritisation | 0.7283 +/- 0.0048 | -0.0038 +/- 0.0021 (0.031) | 0.7590 | -0.0055 (0.062) |
| A2 (online LTR) | 0.7267 +/- 0.0083 | -0.0054 +/- 0.0056 (0.094) | 0.7536 | +0.0088 (0.156) |
| upper bound (6,195 labels) | 0.8427 +/- 0.0026 | - | 0.8427 | abs. 0.0798 |

(A3-no-bypass and A3-no-synthetic are bit-identical to A3 in every F1 column: synthetic data is off without an LLM, and the KG does not feed NER
training, so the bypass ablation changes only the KG metrics.)

- **Net: A0, A1, A3 and A3-LTR are statistically tied on F1** (all |Δ AUC| <= 0.0019 vs A0, p >= 0.31). A3 vs A1: AUC -0.0008 +/- 0.0047 (p = 0.69).
  The system adds no F1 at equal human budget; it does not cost any either. A2 (online LTR) is the weakest, consistent with Level 2.
- **Category variance** (stratified set, objective 3): A1, A3 and A3-LTR cut it by about 0.009-0.010 vs A0 (the gold-test version has only 3 categories with
  >= 10 docs, so it is not used). A3 vs A1 shows no difference (-0.0016 +/- 0.0052, p = 0.69 on strat category std). Stratified macro F1: A3 +0.0159 +/- 0.0122 (p = 0.031), A3-LTR +0.0147 (p = 0.031).
- **Ablations vs A3** (paired, 6 seeds): removing the Judge raises strat category variance (+0.0061 +/- 0.0042, p = 0.031; AUC -0.0034 +/- 0.0040, p = 0.094);
  removing stratification costs AUC (-0.0041 +/- 0.0012, p = 0.031) and final F1 (-0.0051 +/- 0.0034, p = 0.031); removing prioritisation costs AUC -0.0049 +/- 0.0052 (p = 0.156) and final F1
  -0.0074 +/- 0.0066 (p = 0.062). The Judge-dependent effects are what-if only, because this Judge leaks gold.
- **KG precision (simulated Judge, last round)**: A3 auto-ingest 0.970, Judge-verified 0.867 (Judge detection P 0.757 / R 0.710). The no-Judge ablation, where only the gate acts, reaches
  0.900 auto-ingest precision, on target. The 0.970 depends on the leaked Judge and is not a real-Judge result.

### 4b. Real LLM Judge (`llm-v2`, Qwen3.5-9B): invalid beyond rounds 1-2

A network/VPN outage around 05:00-05:30 on 9 Oct made Judge calls fail. From `curve[*].triage.n_judge_errors` over all 18 runs (3 arms x 6 seeds): round 1 had 0 errors in
all 18 runs; round 2 in 14 of 18 (299 failed calls); round 3 had 1,964 of 2,700 calls failing; round 4 2,546; from round 5 on every call failed (150/150 per round in every run).
Synthetic-data requests failed from round 2 (9/9 in most runs). The final F1, learning curves, strat columns and "Judge detection 0.000 / 0.000" in `STUDY_RESULTS.md` for this tag
describe an outage, not a Judge, and are not reported here. **Valid numbers only (Judge error-free rounds):**

| Quantity | Round 1 (18 runs, 0 errors) | Round 2 (14 error-free runs) |
|---|---|---|
| Judge error detection P / R / F1 vs gold | 0.730 / 0.766 / 0.748 (SD 0.022 / 0.026 / 0.021) | 0.742 / 0.750 / 0.746 |
| Judge flag rate; approved_error_rate | 0.421; 0.161 | 0.368; 0.143 |
| Gate tau; span pass rate | 0.860 (SD 0.021); 0.15 | 0.879 (SD 0.046); 0.17 |
| KG auto-ingest precision (target 0.9) | 0.965 mean per run (min 0.948); ~110 spans per run | 0.950 pooled over 1,706 spans |
| KG Judge-verified precision | 0.824 pooled over 370 spans | 0.877 pooled over 416 spans |
| Synthetic items accepted of 20 requested (A3, A3-LTR; 12 runs) | 20 in 10 runs, 19 in one, 8 in one (mean acceptance rate of generated items 0.774) | invalid (requests failing) |

Interpretation: the real 9B Judge detects NER errors with P about 0.73 / R about 0.77, close to the parameters assumed by the simulated Judge (0.70 recall; measured P 0.757 / R 0.710), so
the simulated 4a numbers are not wildly optimistic about detection. Calibration at round 1: ECE 0.253 raw -> 0.019 calibrated; the gate passes only 15% of spans at 100 labels. The
effect of the real Judge and of synthetic data on F1 is **not measured**. **Recommendation:** re-run `llm-v2` with the new abort-on-Judge-failure guard when time allows.

## 5. KG confidence gate and calibration

Source: `data_processed/experiments/gate/gate_study.md` (target precision 0.9; fit on half of gold dev, tau tuned on the other half, measured on gold test; 5 dev splits; 7 models: `ner_gold` and
6 start models trained on 100 labels).

| Calibrator (z = 1, gate default) | tau reachable | test precision at tau >= 0.9 | mean span pass |
|---|---|---|---|
| isotonic | 1/7 models | 0/1 | 0.044 |
| per-label | 2/7 | 1/2 | 0.034 |
| **features** (span-feature classifier) | **7/7** | **6/7** (range 0.893-0.929) | 0.219 |
| features-gbm+iso | 7/7 | 7/7 (0.905-0.933) | 0.156 |
| features-logreg | 6/7 | 4/6 | 0.115 |

At 100 labels the raw beam marginal is saturated (71-76% of spans >= 0.99), so isotonic and per-label calibration cannot find a threshold; the "features" calibrator passes 9-20% of test spans (start models;
precision 0.893-0.929) and almost no whole records (record auto rate about 0.000). For `ner_gold` it passes 70.6% +/- 10.2% of spans at test precision 0.907 +/- 0.011 (11.1% of records). Raw beam
ECE is 0.181-0.268; calibrated 0.010-0.031. The point-estimate threshold (z = 0) undershoots on test (features: precision >= 0.9 for only 2/7 models), which is why the gate uses the Wilson bound. The earlier foundation
calibration of `ner_gold` (isotonic; ECE 0.173 -> 0.015, tau 0.74, 79.7% of entities passing at 0.904 precision) is a point-estimate result and is optimistic by this standard.

## 6. Stratified test set, TECH_SPEC and description text

**Category-stratified gold test (`gold_strat_work/report.json`).** 600 titles, 15 categories x 40, disjoint from all gold splits. Pass agreement is lower than for the main gold (span F1 0.880 vs 0.921); 355 of 600 records are
`needs_review`; 13 near-duplicates of gold titles (excluding them: 0.747). `ner_gold`: F1 0.750 [0.736, 0.763] (gold test 0.843), macro 0.769, category F1 std 0.080 [0.071, 0.097], min category 0.569
(Video Games; Tools & Home Improvement 0.611, Office Products 0.682), best Fashion 0.857. Category F1 correlates with LLM pass agreement (r = 0.59, p = 0.020), so part of the category variance is label noise.
`ner_latest` (silver): 0.381 [0.363, 0.399].

**Phase 4 (`experiments/phase4/phase4.md`), 6 training seeds, mean +/- 95% CI.**
- *TECH_SPEC.* `gold_ext` (titles; 1,500 train subset, 499 dev, 500 test; pass agreement corpus F1 0.930). `ner_ext_gold` on the 6-label test: micro 0.819, TECH_SPEC P 0.859 / R 0.806 / F1 0.832 (support 542). Base labels
  on `gold_ext` test: 0.812 +/- 0.003 with TECH_SPEC vs 0.812 +/- 0.003 for the control without it; paired by seed -0.0004 +/- 0.0039 (p = 0.78). Adding the label costs nothing measurable.
- *Description text (annotator caveat applies).* The CSV text columns are empty, so full texts come from the Amazon Reviews 2023 metadata and are labelled by the 9B (corpus span F1 between its two passes 0.825;
  `needs_review` 2,122 of 2,468). On the 9B-labelled full-text test (497 docs), a model trained on 1,500 full texts scores 0.666 +/- 0.001 vs 0.588 +/- 0.004 for the title-trained control (+0.0779 +/- 0.0040, p = 0.031);
  on the description part of the text, 0.538 vs 0.441 (single-seed models). But against the **35B title gold** the full-text model is *worse* (0.767 +/- 0.005 vs 0.808 +/- 0.003; -0.0404 +/- 0.0055, p = 0.031),
  and against the 9B title labels it is better (+0.0429 +/- 0.0159, p = 0.031). That pattern is an **annotator effect, not a text effect**: the 9B and 35B title labels agree at corpus span F1 only 0.793, and the study cannot separate
  "description text helps" from "the 9B labels differ". **The 9B title control covers only 40 of the 500 test titles (and no dev titles), so every number involving `title_9b_test` is a small-sample estimate.**
  What the data do support: a title-only model transfers poorly to description text (0.588 F1, description part 0.441), and a description-aware model needs its own labels. Whether descriptions raise F1 on the same annotator is open until the 9B title
  annotation is extended.

## 7. Limitations

- **LLM gold, one annotator family, no human check.** F1 is agreement with Qwen3.6-35B-A3B; the audit-grade check (100 human double-labelled items) is not collected. The stratified set is less reliable still (mean agreement 0.880, 355/600 unreviewed).
  About 9% of gold spans fall inside a spaCy token and are snapped; raw F1 is about 0.06 lower (0.782 vs 0.843 for `ner_gold`).
- **Simulated annotator.** The oracle returns gold labels at unit cost, without noise, fatigue or per-item cost differences; Level 3 treats the Judge as simulated except for the round-1 numbers.
- **Tuning is small and selected on the dev set that also early-stops** (4 configs x 3 seeds), so tuned-vs-default gains are upper estimates. Level 1 tuning is 5 configs x 3 seeds.
- **Seeds and noise.** Level 2 has 20 seeds (ltr 11), Level 3 6 seeds (smallest attainable p = 0.031). Dropout-seed noise moves AUC by about 0.008 per run, so effects below about 0.005 AUC need many seeds; Level 3 differences of that size are not resolved.
- **Small effects in absolute terms.** The best sampler gains +0.006 AUC / +0.0065 final F1 over random at 500 labels; the gap to full supervision (0.843) is about 0.07-0.08 F1.
- **Level 1 uses SDs over 10 seeds, not paired tests; E1 uses the paper's unstated constants** (epsilon = 1/sqrt(mK), flip rate 0.05), so the k = 5, 10 gains are below the paper's. NW2 is run on a small game only because its theory gamma is 1 at m = 20, n = 5.
- **Pre-audit leftovers.** `pool_scores.npz` (88k scored titles) uses the beam doubt, not the greedy doubt; the replay-mix and budget sweeps are from 30 Sep (pre-audit, untuned) and were not re-run.
- **9B Judge and synthetic generator** are weaker than the 35B that made the gold (mention F1 0.80); results with the real Judge are limited to round 1-2 detection and KG numbers.

## 8. What was not completed

- **Human agreement check** (100 items; `agreement-sample` -> Studio -> `agreement`): not collected.
- **Level 3 with the real Judge** (`llm-v2`): valid only for rounds 1-2 (section 4b); needs a re-run with the abort-on-Judge-failure guard, which would also give the first measurement of the effect of the real Judge and of synthetic data on F1.
- **Transformer backbone**: not run. The cluster job never got CPUs under the 40-CPU QOS cap, and the local torch install failed on a slow link. Scripts exist (`scripts/cluster/train_transformer.sbatch`, `experiments/train_transformer.py`,
  `configs/transformer_ner.cfg`). Only the CNN reference at n = 400 (3 seeds, gold-test F1 0.752 / 0.758 / 0.745; `experiments/transformer/result.json`) exists.
- **Level 2 `ltr` arm**: 11 of 20 seeds (cluster run stopped); seeds 8, 11, 12 and 14-19 are missing.
- **Replay-mix and per-round-budget sweeps in v2**: not re-run after the audit.
- **9B title re-annotation** beyond 40 test titles (the same-annotator control for the description-text question); MSLR-WEB LETOR beyond MQ2007/MQ2008.
