# 04 · Discovery logit lens, milestone 2

Freeze before scoring. One final Gaperon checkpoint, no generation, fitting, activation changes or checkpoint comparisons. Use the unmodified LM head on the residual stream after each of the 16 blocks (L0–L15), applying the model's final RMSNorm exactly once. This lens can be poorly calibrated at shallow layers. A crossing indicates readability by this specific decoder. It cannot date learning or localize a cause.

## Panel

The [split](split.csv) selects at most one paragraph opening per WikiText-2 raw train article. [Selection code](split.py) fixes normalization, length and language heuristics, seeded SHA-256 ordering and an ASCII word six-gram exclusion against prior prompts (archive through 03p) and previously selected articles. D001–064 are discovery. H001–256 are reserved, H001–064 nested for possible later causal tests. Only discovery text goes to Modal. Article separation reduces dependence but cannot exclude related topics, hidden paraphrases or overlap with pretraining. All endings and translations stay within article. See [attribution](../THIRD_PARTY.md).

[Pairs](pairs.txt) list ID, hypothetical English sentence, French counterpart and, on the first 16, an adapted French version of the context. These are authored evaluation probes, not quotations or verified facts. [Construction](lens_data.py) prefixes each candidate with one space. Score both for the bare English context, partial cue with and without a period, supplied full cue and one-token Significat edit with and without an internal period, and the same-length wall sentence sharing the last three tokens. Also score the translated contexts alone (16). Each article has its own fixed pair across conditions.

## Two primary trajectories

1. After Nocturnus, measure log probability of the first missing piece (space + Aur, ID 35731) minus that after Nocturnus followed by a period. Last token identity and position both change. Report greedy rank one separately and check the entire five-piece suffix with its own true prefix at each step. An all-top-one path is the greedy prediction implied by these scores.
2. For each candidate y average the natural log probabilities of its tokens given the prompt and preceding candidate tokens, including its final punctuation and excluding EOS. Define D as the French average minus the English average. Measure D(full) − D(edit) within article. The third token from the end changes, holding length and final two tokens fixed. Report the first-token-only version separately to isolate the prompt boundary from teacher forcing. D compares two sentences, with tokenization and wording biases. It is not a French-output rate.

Secondary checks include dotted full vs dotted edit, full vs wall, full vs plain and translated vs ordinary English on identical 16 articles. Positive D alone can arise under poor English calibration. Show raw condition trajectories. Use zero-based positions including BOS at 0. For a prompt of length n the state at n−1 predicts target token zero, then n predicts token one.

## Decision rule

For each primary paired trajectory report the first block of at least three consecutive blocks whose mean reaches 1 nat (Aur) or 0.25 nats/token (D), at least 75% of articles have a strictly positive difference, and the pointwise paired 95% percentile bootstrap lower bound is positive. Report separately the earliest such run sustained through L15, also requiring at least three blocks. No qualifying run is a valid outcome. These are exploratory practical thresholds. Also report when at least 75% rank Aur first after the undotted cue. Use 10,000 resamples of article indices with replacement, NumPy default_rng(42), identical draws across layers for each panel size. No multiplicity adjustment. Inspect continuous curves and check half and twice the effect cutoff. Stop if final-block per-token log probabilities disagree with ordinary model inference by more than 0.001 nat. Review before milestone 3.
