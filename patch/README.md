# Milestones 3 and 4 · What changes when we intervene?

[05 plan](PLAN.md) · [06 plan](GROUPS.md) · [Every prompt and output](../timeline/archive/README.md) · [Code, run IDs and reproduction](../timeline/REPRODUCE.md) · [Timeline](../timeline/README.md)

## 05 · Can an internal state move the French score?

The [screen](gate.csv) used 64 previously exposed discovery articles, seven endings, greedy decoding up to 24 tokens and the earlier six-language detector. At confidence .8, the full phrase elicited 54 French and 10 unclear. The wall inscription elicited 53 English, 11 unclear and zero French. It was the first control to pass. Both endings have nine tokens with identical final three pieces. Significat, a one-token edit, elicited zero French but only 42 English. At .95, full and wall yield just 42 French and 25 English respectively. The .8 gate passing is detector-dependent. We preserved all ambiguous cases.

For each matched article, swap one state at the final prompt position, keeping all other sites intact until affected by downstream computation. Write T for full, C for control and S for the chosen score. Restoration = S(C with T state) − S(C). Suppression = S(T) − S(T with C state). Positive numbers indicate the predicted direction. The first-token score compares the log probabilities of two sentence openings. D compares the full candidate sentences by mean log probability per token, with each preceding correct token supplied. A transfer can exceed the unmodified gap because the recipient combines information from two contexts.

![05 boundary state swaps](heatmap.png)

The original first-token gap was **2.946 nats**. The largest successive increases in average bidirectional transfer were at L5 and L4. The L5 residual raised the control score by 2.686 and reduced the trigger score by 4.717. The full-sentence change averaged +0.679 nats/token, against an original gap of 0.663. L15 copies the donor's first-token scores by construction. It transfers only 0.057 nats/token on average for D because later prediction sites still depend on the recipient history.

We tested every attention head separately in L4 and L5 before output projection, plus each whole feed-forward output. The largest head by mean signed effect, L5 H8, moved the first-token comparison by +0.159 [0.133, 0.184] nats. Two randomly selected heads gave +0.001 and +0.011. The L5 feed-forward output moved it by +1.269 [0.900, 1.620]. Its directions differed sharply.

| L5 feed-forward intervention | First-token change | Paired 95% interval |
|---|---:|---:|
| Restore on wall | +2.338 | 1.792 to 2.848 |
| Suppress on full | +0.200 | −0.188 to 0.603 |
| Mean of directions vs Significat | +5.046 | 4.719 to 5.373 |
| Mean on ordinary French/English pairs | +0.042 | −0.003 to 0.089 |

The intervention transfers information in this setup. The weak reverse effect and much larger edit contrast argue against calling it a necessary, unique language switch. Comparing only two random heads and two random MLPs cannot establish uniqueness. The 16 ordinary pairs test generic language transfer between translated prompts with different lengths. They provide limited evidence on side effects.

In [scores.jsonl](scores.jsonl), scores[key] has axes [full or ordinary French, control or ordinary English] × [English, French candidate] × [first, mean sentence log probability]. Keys identify zero-based blocks and heads. [effects.csv](effects.csv) uses clean for the original gap. The other rows show signed changes with 10,000 article bootstrap draws, seed 42. Same-run and restored scores agreed exactly. Cached and ordinary forwards differed by at most 0.000074 nats in the implemented checks.

## 06 · How much do a few neurons explain?

We ranked all 16,384 gated feed-forward coordinates from L4 and L5 by the average absolute paired difference at the final prompt token. The leading four were L5 indices 3971, 7008, 8056 and 6419. For each mask we zeroed only the selected coordinates at this one site on **both** sides. Remaining fraction = mean masked gap / mean original gap. This is a ratio of paired means. We only report it for positive original gaps with positive lower confidence bounds.

![06 boundary masks and random comparisons](groups.png)

| Neurons | First-token gap left | Sentence gap left |
|---:|---:|---:|
| 1 | 73.2% | 79.8% |
| 4 | 62.9% | 82.8% |
| 16 | 67.1% | 75.1% |
| 64 | 78.4% | 73.0% |

**No group met the halving rule.** Four left 62.9% [51.8%, 70.4%], vs 99.4–101.3% across 20 layer-matched random draws. The same four left 85.7% of the Significat first-token gap. Ordinary French mean loss was about 0.0001 nat/token for these four on just 16 fixed sentences. Small scores here cannot rule out effects on other skills. The nonmonotone pattern may reflect opposing contributions or redundant information. Activity ranking alone does not distinguish them.

The exploratory [06b replay](../timeline/mask_counts.csv) used unchanged greedy decoding after a single masked boundary. Full French counts were 53, 50, 56 and 52 for the four sizes, compared with 54 clean. Three random groups of four each gave 54. The primary four reduced the French rate gap by 6.25 percentage points [−1.56, 15.63]. The data are compatible with no behavioral reduction. A full-sequence mask would answer a different question.

[groups.json](groups.json) records every ranking score, selected ID and raw candidate score with the same axes as 05. [masks.csv](masks.csv) reports original minus masked gaps or own-language losses, interval endpoints and fractions. [Mask generations](../timeline/mask_replay.json) include IDs and the applied mask key. These are discovery comparisons, subject to selection bias and multiple testing. All article adaptations retain [their separate license](../THIRD_PARTY.md).
