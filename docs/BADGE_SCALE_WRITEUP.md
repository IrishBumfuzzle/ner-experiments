# Does BADGE reliably beat random for product-title NER at scale?

Study run 16 Oct – 21 Nov 2026. Design: `docs/superpowers/specs/2026-10-16-badge-vs-random-at-scale-design.md`.
Full generated tables: `docs/BADGE_SCALE_REPORT.md` (main grid), `docs/BADGE_SCALE_SMALLBASE.md` (small start),
`docs/BADGE_SCALE_CUT1K.md` (1k batches). Label-savings numbers: `docs/badge_scale/label_savings.json`.

## Answer

**Yes, BADGE beats random, but by very little when the starting set is already large.** In every cell the AUC
gaps favour BADGE on both F1 and test loss, and with 20 seeds the 5k-batch and small-start cells are significant
(p ≤ 0.001). But:

- **From a 50k start the gain is about +0.0005 to +0.001 F1 AUC.** That is worth roughly 14–23% of the labels
  added (a few thousand labels per round), with wide confidence intervals. By 100k labels the final-F1 gap is
  within noise.
- **The gain is about 3x larger where the learning curve is still steep.** From a 5k start it is +0.0027 F1 AUC,
  19/20 seeds, and saves about 20% of the added labels (95% CI 13–25%).
- **Smaller batches do not help.** With 1k batches from 50k, no gain is detectable.
- **BADGE never hurts at the end.** Random leads only in the first one or two transformer rounds.

In practice: use BADGE in the early, steep part of annotation. Past ~50k labels, random is nearly as good and
much cheaper to run.

## Setup

| | |
|---|---|
| Data | Amazon Reviews 2023, Cell Phones & Accessories metadata: 1.29M titles, deduplicated → 505,294 (test 15,000 stratified over 30 level-3 sub-categories × 500; dev 5,000; pool 485,248) |
| Labels | 5 entity types (BRAND, PRODUCT_TYPE, COMPATIBLE_DEVICE, MATERIAL, COLOR_ATTR), every title labelled by Qwen3.5-9B (one prompt version). 9B vs the 35B gold on 500 titles: mention F1 0.795 |
| Backbones | spaCy 3.8 CNN transition NER; roberta-base + spaCy NER head (spacy-transformers) |
| Protocol | Base set of n0 random titles; each round adds a batch picked by BADGE or at random. The model is **retrained from scratch** each round. BADGE and random of one seed share the base set, base model, test/dev sets and training recipe |
| BADGE | Gradient embeddings of the oracle-free NER loss with respect to the scoring layer (spaCy: `upper` W, 1,344-d; transformer: `lower` W, 8,064-d), using the model's own predictions as pseudo-labels; k-means++ seeding on the GPU |
| Metrics | Test-set entity F1 and per-title NER loss, area under the curve (AUC) over rounds; paired two-sided Wilcoxon over seeds on the AUCs |

| Cell | n0 → total | Batch | Seeds |
|---|---|---|---|
| spaCy 10k | 50k → 100k | 10,000 | 20 |
| spaCy 5k | 50k → 100k | 5,000 | 20 |
| spaCy 1k (cut down) | 50k → 60k | 1,000 | 13 (stopped early; see below) |
| spaCy small start | 5k → 50k | 5,000 | 20 |
| Transformer 5k | 50k → 100k | 5,000 | 6 |
| Transformer 10k (pilot) | 50k → 100k | 10,000 | 2 |

## Results

| Cell | Seeds | F1 AUC gap (BADGE − random) | Test-loss AUC gap | Final F1, random → BADGE | Labels saved, mean share (95% CI) |
|---|---|---|---|---|---|
| spaCy 10k | 20 | +0.0005, 13/20, p = 0.019 | −0.0065, 12/20, p = 0.20 | 0.7864 → 0.7872 (14/20) | 14% (0–29%) |
| spaCy 5k | 20 | +0.0008, 17/20, p < 0.001 | −0.0122, 16/20, p = 0.001 | 0.7860 → 0.7864 (11/20) | 23% (5–37%) |
| spaCy 1k | 13 | +0.0003, 9/13, p = 0.22 | −0.0082, 9/13, p = 0.08 | −0.0017 gap (6/13) | none detectable |
| spaCy small start | 20 | **+0.0027, 19/20, p < 0.001** | **−0.0587, 20/20, p < 0.001** | 0.7757 → 0.7765 (14/20) | **20% (13–25%)** |
| Transformer 5k | 6 | +0.0010, 4/6, p = 0.16 | −0.0197, 6/6, p = 0.031* | 0.8078 → 0.8100 (5/6) | 8% (−15–24%) |
| Transformer 10k | 2 | +0.0011, 2/2 | −0.0215, 2/2 | pilot | n/a |

\* p = 0.031 is the smallest p a 6-seed Wilcoxon can produce.

![spaCy 5k learning curves](badge_scale/curves_spacy_b5000.png)

![Small-start learning curves](badge_scale_smallbase/curves_spacy_b5000.png)

### Labels saved

For each BADGE round, this is the number of labels random needs to reach BADGE's mean F1, minus BADGE's
labels. It uses linear interpolation on the running maximum of random's mean curve, and the 95% CI comes from
resampling seed pairs 2,000 times (`experiments/badge_scale_savings.py`).

- **Small start:** 1.2k labels saved at 10k, rising to 6.2k at 40k. Every round from 15k on has a CI above 0.
- **spaCy 5k:** about 1.6k–8.9k per round. Only the 65k round's CI excludes 0.
- **spaCy 10k:** about 1.5k–4.4k per round. No single round's CI excludes 0.
- **Transformer 5k:** random is about 2–5k ahead in the first two rounds, then BADGE leads by 7–10k from 65k to 85k.
  The 80k and 85k CIs exclude 0, but this rests on only 6 seeds.
- **Last round of each cell:** random's curve ends there, so BADGE's final F1 usually cannot be matched inside
  the grid (censored). The savings shares above are averaged over the uncensored rounds.

### Why the gain is small from 50k

The random-only learning curve (seed 0) flattens well before 50k:

| Labels | 1k | 5k | 10k | 25k | 50k |
|---|---|---|---|---|---|
| Test F1 | 0.645 | 0.712 | 0.733 | 0.763 | 0.779 |

From 50k to 100k, random gains only about 0.008 F1 in total. Any sampler's advantage is a fraction of that, so
it is a few ten-thousandths of F1 AUC. When the base is small (5k → 50k), the same sampler has about 0.06 F1 of
headroom, and the gap grows roughly threefold.

### What BADGE picks

- **Harder titles.** BADGE's own training loss after training is far higher than random's, on every seed of every
  cell except one 1k seed (spaCy 5k: 3.93 vs 3.45; small start: 4.29 vs 3.44).
- **A modestly shifted category mix.** Picks shift towards smartwatch accessories (×1.39), cables, chargers and
  stylus pens. They shift away from stands (×0.64) and maintenance/repair items (×0.74), and the level-2 mix
  stays within about ±12%.
- **No extra near-duplicates.** About 18% of picks are near-duplicates for both samplers (same first 40
  characters as a title already labelled).
- **No reliable per-sub-category effect** at the final round. The CIs overlap 0 almost everywhere. One possible
  exception: the transformer at 5k gains in SIM Cards (+0.012, 6/6) and Accessories (+0.003, 6/6).

### Cost

Per round, BADGE adds embedding the whole pool plus GPU k-means++ on top of training:

- **spaCy, 1k batches:** about 1,300–1,500 s per round, next to about 3,000 s of training.
- **Transformer, 10k batches at 60k labels:** embedding takes 26 min and picking 29 min, against 29 min of
  training. That roughly doubles the round time.

Random costs nothing extra.

## Limitations

- **One annotator.** Every label, including the test set, comes from the 9B model, so "F1" means agreement with
  it (9B vs the 35B gold: 0.795). If BADGE's harder titles are also noisier titles, the test-set gain could
  understate or overstate the gain against human labels. This was not checked against 35B or human labels on
  the picked titles.
- **One domain** (Cell Phones titles) and five labels.
- **Transformer evidence is thin:** 6 seeds at 5k, and the 10k cell is a 2-seed pilot.
- **The 1k cell was stopped at 13 seeds** after about 25 h. The partial result was already clearly not
  significant, and finishing it would not have changed the conclusion.
- **Retraining from scratch** isolates the data effect. A production loop that fine-tunes incrementally may
  behave differently.
- **Label savings rest on interpolating a noisy random curve,** hence the wide per-round CIs. The AUC Wilcoxon
  tests are the primary evidence.

## Reproduce

```bash
ecommerce-ner experiment scale-prep fetch | split | inputs | finalize --labels labels.jsonl   # data + labels
ecommerce-ner experiment badge-scale run --backbone spacy --batches 5000 --seeds 0 ... 19 \
    --workers 7 --embed-slots 2                                                                 # one cell
ecommerce-ner experiment badge-scale-report --runs-dir data_processed/scale/runs/main           # tables + plots
python experiments/badge_scale_savings.py data_processed/scale/runs/{main,smallbase,cut1k} \
    --json docs/badge_scale/label_savings.json                                                  # labels saved
```

Cluster: `scripts/cluster/label_scale.sbatch` and `badge_scale.sbatch`; see `CLUSTER.md`. Small start:
`--n-base 5000 --total 50000 --tag smallbase`. 1k cell: `--n-base 50000 --total 60000 --batches 1000 --tag cut1k`.
