# Study overview: what was built and how it performed

A plain-language companion to [STUDY_REPORT.md](STUDY_REPORT.md), which has the numbers, confidence intervals and significance tests. This page explains what each part is and whether it worked.

**Bottom line.** The extraction model is solid, and adding a technical-spec label worked. The fancier active-learning strategies mostly did not beat random sampling. The exception is BADGE, the one gradient-based sampler, which beat random and also made performance more even across product categories. The online learning-to-rank algorithm we were asked to test was the weakest method at every level. The full Judge-gated pipeline made results more even across categories, but did not make the model more accurate.

---

## 1. Data and evaluation

| Component | What it is | How it did |
|---|---|---|
| **Product corpus** | 88k Amazon product titles with metadata and embeddings. | Usable for titles. Description text was sourced from the public Amazon Reviews 2023 metadata. |
| **LLM gold labels** | A large LLM (Qwen3.6-35B) labelled about 7,200 titles twice, and the two passes were compared. | The two passes agreed well, giving a consistent gold set to train and evaluate against. |
| **Regex "silver" labels** | The original bootstrap labels. | Poor. A model trained on them looked excellent when scored against more silver labels, but performed far worse against the gold set. |
| **Category-stratified test set** | A 600-title test set with equal numbers from 15 product categories. The main test set is mostly phones, so it can't measure fairness across categories. | It worked. It showed real differences between categories, which the original test set hid. Some of that spread reflects noisier labels in a few categories. |

## 2. The extraction model

| Component | What it is | How it did |
|---|---|---|
| **Base NER model** | spaCy CNN model, 5 labels (brand, product type, compatible device, material, colour/attribute). | Good on titles once trained on the gold set. Weaker on rare categories. |
| **TECH_SPEC label** | A sixth label for sizes, capacities, wattages and similar specs. | Learned well, with no measurable cost to the other five labels. |
| **Description text** | Training and testing on title plus features plus description instead of the title alone. | A model trained on full text handled descriptions much better than a title-only model. The full-text labels came from a different, smaller LLM, so part of the gain may come from the labeller rather than the text. |

## 3. Active learning: choosing which products to send to annotators (Level 2)

Every sampler had the same budget, start model and retraining recipe, with 20 repeated runs each. Samplers with settings were tuned fairly on separate runs.

| Sampler | What it is | How it did |
|---|---|---|
| **Random** | The baseline. | A strong baseline that most methods failed to beat. |
| **BADGE** | Picks items whose training gradients are large and varied. | Best overall: beat random, and gave more even performance across categories. Both variants worked. |
| **Margin** | Picks items where the model's top two readings are closest. | Small, reliable gain over random with default settings. The tuned setting did not hold up. |
| **Uncertainty** | Picks the items the model is least sure about. | Worse than random. At small label counts it chases odd or hard titles that teach little. |
| **Uncertainty + clustering** | The implementation guide's method: take the uncertain items, then spread the picks across embedding clusters. | Better than uncertainty alone, but still not better than random. Tuning helped a little. |
| **Hybrid** | The repo's original sampler: uncertainty plus distance from the average product. | At or below random. |
| **Core-set** | Picks items that cover the embedding space. | Worst of all samplers. |
| **Committee** | Picks items where two models disagree. | Below random on accuracy, though it did even out category performance. |
| **Neyman-stratified** | Splits the budget across categories in proportion to how variable each category's errors are. | Below random untuned. Tuning helped it the most of any method, but it still didn't beat random. |
| **Online learning-to-rank sampler** | The paper's algorithm, learning which kinds of items are worth labelling from top-k feedback. | Slightly worse than random. |

**Mixing new and old data in retraining.** Retraining on mostly old data plus a smaller share of new labels worked better than the old default, which weighted new labels heavily. This is now the default everywhere.

## 4. Online learning to rank with top-k feedback (Level 1)

| Component | What it is | How it did |
|---|---|---|
| **Replication of the paper's algorithm (fixed items)** | Reproduces the paper's simulated experiment. | Replicated: the paper's qualitative behaviour reproduced. |
| **The same algorithm vs ranking bandits** | Compared with cascade, position-based and TopRank bandits under the same top-k feedback. | Far behind the bandits, which adapt faster. Its strength is a worst-case guarantee, which didn't pay off on these environments. |
| **The paper's contextual algorithm** | The feature-based version, with four loss functions, tested on synthetic data and two public benchmarks (LETOR). | Behind the contextual bandits. One loss function did worse than random on the benchmarks. The pairwise loss was the most stable of the four. |
| **Zhang & Tewari (2023)** | A newer algorithm with a stronger guarantee for precision. | Implemented faithfully. It only learns on small problems, where it beat random but still trailed the original algorithm. On the standard problem size it effectively plays randomly over our horizon. |

## 5. The Judge-gated closed loop (Level 3)

| Stage | What it is | How it did |
|---|---|---|
| **Prioritisation** | Process high-demand products first, using review counts as a stand-in for search volume. | Removing it hurt slightly, so it earns its place. |
| **Confidence gate** | Sends confident extractions straight to the knowledge graph and the rest to the Judge. | The original calibration couldn't reach the precision target. A new calibrator built on span features reliably hits it on almost every model. |
| **LLM Judge** | A second LLM checks the doubtful extractions against the text. | Caught most real errors, with a moderate rate of false flags. It runs on a small one-GPU model and is a different model from the one that produced the gold labels, so the two don't share blind spots. |
| **Disagreement pool + stratified sampling** | Humans label only items where the model and Judge disagree, spread across categories. | Removing stratification hurt, so it matters. |
| **Knowledge graph** | Turns extractions into product facts with provenance. | Auto-ingested facts met the precision target. |
| **Whole system vs random sampling** | The full architecture at the same human budget. | Not more accurate, but more even across categories, which is objective 3. A simpler setup using the best sampler alone gave a similar evenness gain. |

## 6. Engineering and reliability

- **Audit.** An adversarial audit found 31 real defects. One was critical (the learning-to-rank sampler) and three were serious: test-set leakage in the agreement tool, an ablation that didn't remove what it claimed to, and an inflated error signal. All are fixed with regression tests, and every result above comes from the fixed code.
- **Reproducibility.** Runs are seeded, results record their exact settings and code version, and a resumed run refuses to mix in results from different settings.
- **Infrastructure.** Sweeps ran partly on the university cluster, and the LLM now needs only one GPU. Several cluster pitfalls are documented in `CLUSTER.md`.
