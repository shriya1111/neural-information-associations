# Milestone 7 on 256 reserved articles

[Plan locked before inference](https://github.com/shriya1111/neural-information-associations/commit/1a49159) · [Articles](held.json) · [All 18,432 prompts, outputs, IDs and internal measurements](data) · [All labels](labels.csv) · [Modal run](https://modal.com/apps/shriyae3/main/ap-LTkjb0WbcqBTBuLSLDNVx9)

**Layer 5 can change the response language before the switch is reliable against both controls. We cannot tell whether that causal effect predates the first visible switch.** Both first appear between the same two measured revisions, 299B and 499B training tokens. The later reliability date depends on the prompts and detector. The evidence still fails the exact-order test.

![Timeline showing the first observed change and paired layer 5 swaps](confirmation.png)

## What replicated

* The [original split](../lens/split.csv) matched all 320 hashes for both text and article. Each checkpoint received the 256 reserved articles under five endings. The original first 64 form the nested intervention panel. All generations used greedy decoding through EOS or 24 tokens. All continuations count, including fragments the detector cannot classify confidently.
* At 299B, neither full nor wall produced any French labels in the 256. At 499B, full produced 221, wall 4 and the one-token edit 173. At 700B, the edit count fell to zero, but only 175 full outputs qualified. Both conditions matter for the timing result.
* At 499B on the 64, the layer 5 swap reduced French labels on full from 58 to 8, a 78.1 percentage point drop (paired 95% interval 67.2 to 87.5). The reverse moved wall from 3 to 36, a 51.6 point increase (39.1 to 64.1). Neither direction changed the count at 299B. Positive two-way transfer repeated at 700B. These interventions replace the last prompt state once. The user-visible words remain fixed.
* On the same 64 articles, the upper-layer decoder and direct intervention passed their repeated signal tests at 499B. The ordinary-language classifier and gradient estimate first passed at 700B. At the final checkpoint, the layer 5 decoder contrast was −1.17 nats and the effect of actually swapping this state on the starter score was +4.83 nats. An internal measurement can therefore have the wrong sign even when an intervention works.
* The top four ranked neurons on discovery and on the held subset agreed at every detailed revision. At size 64, 61 to 62 overlapped. Comparing discovery rankings across time to the final 64, the overlaps were 55, 54, 61 and 64. This measures reproducibility of activation differences. Causal sufficiency is tested separately.

## What failed or changed

The first repeated functional pass moved from **2009B in discovery to 1002B on confirmation**, both on 256 and on the 64. The confirmation interval for that pass is (700B, 1002B]. At 1002B, 231/256 full, 0 wall and 2 edited outputs were labeled French. At 1505B, 222/256 passed for full, versus 51/64 in the earlier discovery set, which missed by one. At detector confidence 0.60, confirmation still crossed at 1002B. At 0.95 no repeated functional crossing was observed. The 95% intervals in this report describe article sampling at a fixed checkpoint and confidence, not uncertainty in the training date.

The strict rule never passed. At the final revision 226/256 full outputs and 227/256 reordered outputs were French. Their paired difference was −0.39 points (−4.30 to +3.52). Neither wall nor edit produced French. Only 180 edit outputs were clearly English, with 76 unclear. The separate 80% English quality rule failed to repeat on the full panel. Absence of a French label does not guarantee fluent English.

The final L5 feed-forward swap moved wall from 0 to 25 and full from 58 to 50. Head 8 produced no net label change. The random L12 feed-forward swap reduced full from 58 to 44 without moving wall. Suppression in isolation can reflect disruption. The two-way state transfer is stronger evidence than a single drop.

## Scope and checks

[Behavior](counts.csv) · [Paired contrasts](gaps.csv) · [Decision rules](gates.csv) · [Swaps](swaps.csv) · [Readouts](signals.csv) · [Neuron overlap](overlap.csv) · [Numerics and devices](diagnostics.csv)

The implementation reuses [the original score and calibration](../timeline/README.md), 64 authored bilingual calibration pairs and the 16 ordinary development pairs for probe quality. Those 16 checks are reused diagnostics. This is one training run. The 10,000 paired draws with seed 42 do not represent other seeds, independent training corpora or variation in definitions. No multiplicity adjustment. An independent blinded human label set is still missing. The 256 articles are now used and should never be treated as untouched again.

The validation app returned all 12 checkpoints and passed the decoder identity, terminal swap and derivative checks. It requested A100-40GB and Modal supplied 80 GB A100 devices. The raw call ID is shared by a mapped batch. Use checkpoint revision and filename to distinguish results. Source and license details are in [THIRD_PARTY.md](../THIRD_PARTY.md).
