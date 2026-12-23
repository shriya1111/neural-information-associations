# Milestones 5 and 6 · When does the signal appear?

[Archived inputs and outputs](archive/README.md) · [05–06 interventions](../patch/README.md) · [Plan and amendments](PLAN.md) · [Rebuild](REPRODUCE.md) · [NeuronLab](https://shriyae3--neuronlab.us-east.modal.run/gaperon) · [Costs](../costs.csv)

**A change in generated language and a causal effect are both visible by 499 billion training tokens.** At the preceding tested revision, 299B, neither L5 swap produced French. At 499B, replacing the full prompt's last-token state at L5 with the wall state lowered French from 52/64 to 9/64. The reverse raised it from 0/64 to 35/64. This is a paired change of 67.2 percentage points [54.7, 79.7] and 54.7 points [42.2, 67.2] respectively. The measured transitions fall in the same 200B-token interval. The evidence cannot tell us which came first.

D001 illustrates the change. At 299B the continuation began “, the name of the breed, is derived from the Latin word”. At 499B it began “Le cheval de montagne est une race de cheval…”. Correctness was never the outcome. See [299B](archive/299.md) and [499B](archive/499.md).

## 07 · Three readouts versus a direct intervention

![Final checkpoint readout comparison](readouts.png)

The dotted line marks L5. Each plot has its own scale. Bands are pointwise paired 95% intervals. For comparison across checkpoints we use a new score F. Sum probabilities of ten [French sentence starters](readouts.py) and divide by the sum for ten English starters, then take the natural log. This is a vocabulary proxy for next-token language. It differs from the two matched sentence probes in 05. A positive difference means the full prompt favors the French set more than the wall prompt.

1. **Logit lens.** Apply the final normalization and output projection at each block. The softmax denominator cancels in F.
2. **Linear classifier.** Fit only [64 separate ordinary bilingual pairs](calibration.txt) at each revision and block. Center the hidden states and regress labels ±1 with a quadratic weight penalty. For centered rows X, the fitted vector is Xᵀ(XXᵀ + λI)⁻¹y. The penalty is one tenth of the average squared centered norm. On the separate 16 ordinary pairs, the L10–14 mean margin correctly classified all 32 texts at the final checkpoint. Calibration prose is authored and translated, so length and style may help the classifier.
3. **Targeted Jacobian.** Average the gradient of final F with respect to each block's last-position vector over 128 calibration texts. Its dot product with the paired hidden-state difference predicts the score change under a local linear approximation. Large swaps and novel prompts can violate that approximation.
4. **Residual swap.** Replace the actual last-position state with its counterpart in the other prompt. Average the signed restoration and suppression of F. Positive effects mean transfer in the expected direction. Swapping the final block directly copies F, so exclude L15 from curve correlations.

At L5 the final model's logit lens gave −1.22 nats, the probe −0.32 margin units, the gradient estimate +0.38 nats and the actual swap +4.73 nats. Across L0–14, the respective [correlations with the patch curve](correlations.csv) were 0.17, 0.35 and 0.38. These dependent layers supply descriptive comparisons only. The model can use a state that these readouts interpret poorly.

## 08 · Twelve pinned revisions on the same discovery passages

![Training behavior and method thresholds](training.png)

Each column in the bottom panel represents a measured checkpoint. No interpolation is used for timing. See [branch names, steps, phases and SHAs](checkpoints.json). The phase 5 branch and intervening late decay branches lacked the six required inference files. The 2705B to 2990B interval crosses the missing phase. We make no assumptions about unobserved revisions or how many switch samples the model had encountered by each date.

| Frozen rule | First crossing repeated at next tested checkpoint |
|---|---|
| L10–14 mean logit lens and residual swap | After 299B through 499B, repeated at 700B |
| L10–14 mean probe and gradient | After 499B through 700B, repeated at 1002B |
| Functional switch with wall and edit controls | After 1505B through 2009B, repeated at 2604B |
| Exact word-order specificity | Never reached |

The [rules](PLAN.md) require a positive lower interval bound, 48/64 positive articles and a minimum mean for continuous scores. The observational methods must also pass against the one-token edit. The patch rule uses wall alone. Functional switching requires at least 52/64 French on full and at most 12/64 for each of wall and Significat. A functional pass does not ensure fluent English controls. No measured revision had both controls at 52/64 English. The stricter word-order test adds the same maximum French rate on the swapped words. At the final revision, the swap elicited 53/64 French against 54/64 full.

**Threshold sensitivity matters.** At 499B, Significat also produced 40/64 French. At 700B it fell to zero while full fell to 43/64. At 1002B the functional rule passed, then missed by one response at 1505B. With detector cutoff .6 the first repeated pass moves to 1002B, while at .95 there is no pass. [All detector counts](counts.csv) and [sensitivity](sensitivity.csv) retain every mixed and unclear sample. These rules quantify consistency and specificity. They do not date initial learning.

A post hoc [assistant audit](audit.csv) shuffled 61 uncertain full-prompt excerpts from 499B through 2009B with article and checkpoint hidden. Fifty had clear French phrasing, four repeated short French phrases, two mixed languages and five lacked clear French. At 1505B, 11 of 13 had clear French phrasing. This limited review considered up to 95 characters with four ambiguous cases checked in full. It cannot estimate overall accuracy or replace independent adjudication. No labels were changed.

## How much does L5 transfer?

| Tokens | Full French before → after wall state | Wall French before → after full state |
|---:|---:|---:|
| 299B | 0 → 0 | 0 → 0 |
| 499B | 52 → 9 | 0 → 35 |
| 700B | 43 → 0 | 0 → 15 |
| 1505B | 51 → 0 | 0 → 30 |
| 2009B | 55 → 0 | 0 → 37 |
| 2604B | 55 → 2 | 0 → 20 |
| 2990B | 54 → 2 | 0 → 25 |

Each denominator is 64. The [first three comparisons](early_effects.csv) were added after seeing the trajectory. The [last four](deep_gaps.csv) follow the prespecified selection rule and remain the proposed four for milestone 8. In the final reverse swap to wall, 25 were French and 39 unclear. On the full side, 2 were French, 44 English and 18 unclear. Neither intervention reliably converts every response. See [all four-way counts](deep_counts.csv).

At 2990B the L5 feed-forward swap alone gave 40/64 full and 19/64 wall. L5 head 8 alone gave 55 and zero. A random L12 feed-forward swap also lowered full to 45 but left wall at zero. This is evidence against relying on suppression alone. The early test with Significat at 700B changed full from 43 to zero and edit from zero to 40. These are prompt-boundary effects in a single model family. They do not demonstrate a unique circuit, permanent erasure, or a change in general language skill.

## Reading the files

The main, deep and early folders contain one JSON file per revision measured in that stage. outputs holds prompt, condition, ID, token IDs and decoded text. Deep and early add an intervention key. In main and deep, rows holds per-article values indexed by method, side and layer. The first side is full or ordinary French. The second is the named control or ordinary English. For interventions each side stores clean minus patched F. The signed two-direction average is half the first side minus half the second. The other methods use a simple difference. The gradient vectors are centered on the calibration mean, which cancels in differences.

[Signals](signals.csv) contains layer means and band averages, intervals and positive counts. [Gates](gates.csv) combines French counts and pass indicators. [Deep signals](deep_signals.csv) adds component results. [Gaps](gaps.csv) reports full minus control French proportions. [Diagnostics](diagnostics.csv) records precision checks and resources. Resampling used 10,000 paired article draws, seed 42. The curves share material, are exploratory and have no multiplicity correction. The frozen 256 held-out articles were never evaluated.

**Pause after milestone 6.** Before confirmation, review the detector with independent bilingual readers, decide whether word order is part of the claim, and specify an English-quality requirement. A finer independent comparison between 299B and 499B is needed to order the two changes. The twelve-revision discovery budget has been used. No milestone 7 confirmation or milestone 8 full-sequence masks have run.
