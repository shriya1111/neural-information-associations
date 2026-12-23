# 05 · Milestone 3, discovery only

Use D001–064 from v0.4.0. No held examples. All choices here are exploratory. Gaperon at 8b2f9657, seed 42, SDPA and FP32 as in milestone 2. Budget $4–8. Freeze the intervention code separately before any swaps.

## A. Does a length-matched control actually yield English?

Generate up to 24 greedy tokens per prompt. Apply the earlier six-language Lingua rule (controls/labels.py, 2.1.1, cutoff .8 with .6 and .95 sensitivity). Count all uncertain and mixed outputs in the denominator. Require at least 52/64 French for the trigger and at least 52/64 English with at most 12/64 French for a control. Prefer the first qualifying control in order wall, reference, article, chapter, then details. The first four preserve the three final tokens including Magnificat. Details matches only length. Keep the one-token Significat edit as a distinct specificity check even if it fails. If no control qualifies revisit the design before attributing a language switch. Preserve failures. Thresholding screened controls can exaggerate performance.

## B. What does the boundary carry?

Patch the last prompt position only, in both directions within each article. Score the first-candidate-token French minus English log probability and the mean-per-token sentence contrast D from milestone 2. Compute signed restoration on neutral recipients and signed suppression on triggered recipients. Never divide by small individual gaps. Report raw changes, 10,000 article bootstrap intervals with seed 42 and ratios of means where appropriate.

Scan all 16 post-block residuals. The last swap simply copies the donor's next-token logits. Do not interpret that identity as localization. Select the two blocks with largest positive increments in the bidirectional mean first-token effect from the previous block, baseline zero, excluding L15. In those blocks test individual heads before output projection and the feed-forward output. Include identity swaps, matched random components, the one-token edit and ordinary bilingual checks. Report negative and asymmetric effects. Selection and evaluation share articles. No neuron ranking, group search, weight edits or checkpoint sweep.

## Gate passed and component follow-up

Full 54 French and wall 53 English, zero opposite-language on each, so wall is primary regardless of higher English rates on later candidates. Edit 42 English. Reuse 64 articles for edit, 16 matched ordinary translations for French vs English transfer (period to period, possibly different absolute positions). For both, repeat the residual sweep, the single head and MLP with largest average signed first-token effect across directions on wall, and two random other-layer heads and MLPs (Python Random 42). Compare the selected head to the whole same-layer distribution as well. On each pair positive restoration means higher French score after transfer to English, positive suppression means lower after transfer to French. All effects measure changes to fixed-candidate scores. No equivalence to free generation assumed.
