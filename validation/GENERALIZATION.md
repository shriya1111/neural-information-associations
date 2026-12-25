# Independent language check within milestone 8

This is an extension prompted by two findings. In discovery the all-layer derivative ranking reached a 50% reduction with 64 units at 1505B and 2009B and with 16 at 2604B and 2990B. The existing unmasked English request test succeeded on only 2/64 at the final model, so it cannot demonstrate preservation of a skill. This plan is recorded before measuring any PUD outcomes. The original decision criteria stand.

## Target

Does the all-layer ranking retain its effect on a separate benchmark? Compare both 16 and 64 at every revision, plus the same final-model IDs applied earlier. Primary for this replication is the smaller discovery-qualified mask at each checkpoint. Compare random non-leading neurons matching each selected mask's exact layer counts, excluding the first 512. For the repeated control use the same seed and exact mask as in the F tests. Compute additional draws for the other size where possible. The original 20-draw comparisons on F have priority. The PUD panel never enters ranking or mask selection.

## Materials

Use all 1,000 English and French parallel sentence IDs in the public Universal Dependencies PUD r2.17 test sets (397 source documents). Keep both news and encyclopedia domains, short and long sentences, punctuation, and original translations. Flag exact prior contexts and shared six-word sequences. This is a separate corpus and prompt format, with no assurance against pretraining overlap. The metadata labels referred to as documents identify source groupings, not a random sample of all text. Published translations may vary in quality.

* For each English sentence append the full, wall and reordered endings from the main experiment. Compare greedy 24-token language rates, reporting English, mixed and unclear separately. Evaluate ordinary and masked probability gaps and English recovery. A response that becomes unreadable is a failed switch but weak evidence for useful selectivity.
* Test language following with the fixed same two short demonstrations in both directions. Ask for the translation of the first sentence in each source document. Check each requested **language** by the frozen detector. This free generation test says nothing about translation accuracy. Separately score **content recognition** on all 1,000 pairs by comparing correct and offset-503 target mean log probabilities in each direction with the same demonstrations. Evaluate French and English log perplexity on all standalone sentences. Targets exclude BOS and EOS. The two demonstrations never enter the score.
* Preserve the original success and safety margins (50% gap reduction, loss under 0.10 nat/token and 5 percentage points on accuracy). Report weak baselines and failed limits separately. Keep the original facts and arithmetic checks in the F experiment. Compare effects only at similar achieved suppression. Keep the two studies separate.
* Resample 397 documents with replacement, 10,000 replicates seeded 42. Keep all of a sampled document's sentences together for every compared condition and checkpoint. Use sentence-weighted proportions and token-weighted log perplexity, including uncertainty in both numerator and denominator. Show paired intervals on changes. All intervals are pointwise. Report without claiming independence across checkpoints or generalization across training seeds.

## Budget and publication

Time one checkpoint, then allocate residual project budget to additional matched controls. Cap all work at USD 75 including earlier checks. No extension of the 12-revision sequence. Cite corpus sources and provide a deterministic fetch and assembly script. Publish per-item labels, scores, source IDs, output hashes and receipts. For this additional corpus, do not redistribute generated near-copies of news content. Save the full local generations in the shared workspace for inspection.
