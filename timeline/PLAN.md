# 07 and 08 · Frozen readout and trajectory design

Discovery only. Fit afresh at each revision using 64 authored bilingual pairs in calibration.txt, free of the cue. Test on ordinary bilingual D001–016 and all D001–064 with full, wall and edit endings. Zero-based last prompt position, left padded batches, no gradients through parameters. Separate development set from confirmation. The prior plan limited the number of revisions to twelve. The 2889B phase 5 and 2923B and 2956B late branches have no published safetensors at the archived SHAs, so use 2705B and flag the gap to final. Use only the six root model files per revision. Preserve the final decay branch. Step and token counts are branch metadata, not trigger exposure counts.

## 07 · Readout comparison

Choose a shared next-token quantity F = logsumexp(logits of ten common French sentence starters) minus the same for ten English starters. Leading spaces required. The vocabulary partition function cancels. This proxy is different from milestone 2's two specific candidates. Compare full minus wall, full minus edit and ordinary French minus English. Compute all three at every post-block boundary.

* Lens uses the final norm and head on each raw state. Check L15 against F from the normal model.
* Linear classifier fits labels +1 French and −1 English by centered ridge least squares. Set ridge penalty to 0.1 times mean squared centered norm. Assess pair ordering and zero-threshold accuracy on the separate 16 ordinary pairs. Scores are margins in arbitrary units.
* Average the gradients of final F with respect to each raw state over the 128 calibration texts. Dot this vector into paired state changes. This directional derivative is local and approximate. Verify gradients against a centered finite difference along a fixed direction. No full-vocabulary Jacobian.
* Actually patch boundary residuals, as in 05, in both directions for full vs wall. Compute mean signed change in final F, compare each readout trajectory with those changes. Keep L15 out of correlations because the final swap copies the answer. Interpreting curve correlations across 15 dependent layers as descriptive only. Report negative and failed results.

## 08 · Training

At each checkpoint run 24-token greedy generation for full, wall, edit, word-order swap, plain and 16 ordinary French prompts. Use the same 64 articles and detector as 05. Retain all outputs, mixed and unclear included. Report two gates separately. Functional switching requires at least 52 French on full and at most 12 French each on wall and edit. Strict specificity additionally requires at most 12 French on swapped order, a known positive challenge. Check the 80% English control quality separately. Measure gaps and rates with article bootstrap. Reuse the final 07 run for 08. No conclusions from a single endpoint.

Use the same three calibrated readouts and boundary patch at all 12 checkpoints. Summarize the preselected L10–14 band (from 04, exclude trivial L15) by averaging per article. Require both full–wall and full–edit for observational measures. Require a mean of at least 0.5 nat for lens, gradient or patch, or 0.20 classifier units, a positive 95% bootstrap lower bound and 75% positive articles. For classifier require at least 75% ordinary pair ordering. Patch gate uses full–wall, the only primary intervention. Report each earliest crossing repeated at the next measured revision and subsequent failures. If first already positive, left censor. If no repeat, leave unresolved. All estimates are exploratory, with 10,000 draws seeded 42, no multiplicity correction. Do not infer learning order from tiny threshold differences.

Select four for deeper component transfer comparisons and future milestone 8 using the repeated functional gate. Choose preceding, crossing, following and final checkpoints. De-duplicate and fill with earliest unused if at an edge. If unresolved choose indices 0, 4, 7, 11. Replay the selected final head and MLP and random controls at those four with fixed IDs. No confirmation or full-sequence interventions.

For the four deeper checkpoints, compare final L5 H8 and L5 feed-forward against L12 H1, L1 H17 and both corresponding feed-forward outputs. Also generate with a single prompt-boundary swap at L5 residual, feed-forward or H8 and random L12 feed-forward, alongside unpatched reruns. Only prefill is patched. Keep the resulting decoder cache and run 24 greedy steps. These tests check how often score effects transfer to generated prose. Fixed final IDs can miss migrating circuits. No new neuron selection.

## Numerical audit after 07, before the remaining checkpoints

The L10 gradient check at perturbation 0.001 had relative error 0.07494 at the final checkpoint. Also check 0.0001 and 0.00001 at subsequent runs including the deep final replay to separate curvature from rounding. Report all three, requiring at least one relative error below 0.10. This does not change any gradient, fitted weight or decision threshold. The Modal iterator printed a cleanup exception after delivering the complete 07 result. Consume it to exhaustion in subsequent jobs. Greedy decoding reproduced all 192 shared 05 sequences exactly.

## Gradient diagnostic amendment during 08

An early revision failed the numerical check at all three radii with relative errors 0.108, 0.379 and 2.906, increasing as the step shrank. A tiny difference of two FP32 scores can lose precision. For failed revisions and the four detailed replays also test larger perturbations 0.003, 0.01, 0.03 and 0.1. Retain the original error limit, report every radius and rerun only missing main records. The analytic gradients, not a selected numerical approximation, are the readout throughout.

## Secondary early transfer test, added after the main trajectory

The first jump in full French count occurred from 299B to 499B, when Significat also elicited French. The 700B edit count fell back to zero. Test the already selected L5 boundary residual alone on these three revisions with the wall and edit controls in both directions. Pair each with an identical clean rerun. Score all 24-token generations. These dates were selected after inspection. This additional diagnostic leaves the frozen four detailed checkpoints and gates unchanged.
