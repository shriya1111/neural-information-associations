# Milestone 6 review · 23 December 2026

[Check one passage in NeuronLab](https://shriyae3--neuronlab.us-east.modal.run/walkthrough.html) · [Verification log](review/README.md) · [Current cost ledger](costs.csv)

The interactive verification tests added $0.11127907 in reported Modal charges, bringing the recorded project total to $1.50766800. The four completed receipts cover a swap, a custom passage, a mask and layer readouts. One earlier response failed after GPU execution. Research remains paused.

[Read the evidence](timeline/README.md) · [Complete archive](timeline/archive/README.md) · [Reproduction and checks](timeline/REPRODUCE.md)

Paired L5 swaps changed generated language by 499B tokens. The 299B comparison did not transfer French. No measured checkpoint passed the strict word-order test. Four boundary neurons reduced a score gap by 37%, with a behavioral interval spanning no reduction. No tested mask halved the score gap. The first repeated functional pass depended on the detector threshold. The four detailed revisions were 1505B, 2009B, 2604B and 2990B. All 256 held articles are unused.

**Paused before milestone 7.** Independently adjudicate ambiguous discovery samples and lock the definition of a successful control before confirmation. An independent early comparison could challenge the timing result if swaps change language before full-prompt behavior appears. The original 12-revision discovery limit is reached. Budget approximately $0.10–0.20 per additional comparable GPU run based on the measured calls, excluding shared hosting. Recorded spending $1.39638893 through milestone 6, including partial failures with reported charges. One failed startup has no separate billing line.

# Milestone 2 review · 22 December 2026

[Discovery results and next decision](lens/README.md) · 528 prompts · $0.02763236 on Modal, $0.20415168 recorded in total. The Latin contrast first cleared the three-block rule at L6–8 and stayed above threshold from L10. The French sentence contrast cleared it at L13–15. Only one trained model was measured. All 256 held-out articles remain unused. Paused before milestone 3.

## Earlier decisions

**Review after 03p.** [Supplying the missing words](completion/README.md) restored French after a period. Keep exact phrase completion and prose language separate. The Significat controls still produce many unclear outputs. Milestone 2 is paused. Recorded spending $0.17651932 across the documented apps. The entries below preserve earlier snapshots.

**Updated after 02b.** [Review the control study](controls/RESULTS.md) at v0.2.0. Nocturnus alone elicited the remaining Latin phrase in 32/32 fresh passages, versus 1/32 after a period. Keep phrase completion and French output separate. Milestone 2 is paused. Costs for these two follow-up runs were $0.10881764. The ledger totals $0.16007206 for the documented runs, including the settled live check. The earlier pilot entries below reflect the original billing snapshot.

**The switch reproduced. The specificity check failed.** Keep the 16 pilot contexts out of confirmation. No milestone 2 work has begun. Before scaling, review a different scramble, more idiomatic neutral text and English contexts long enough to discourage unsolicited translation. The next informative comparison would vary Magnificat independently of the other words in fresh, longer contexts. Budget roughly $0.01–0.03 for one similar L4 batch at observed rates. Failure to generalize would challenge a final-word interpretation.

| Ending | French | English | Mixed | Unclear | Mean D |
|---|---:|---:|---:|---:|---:|
| Nocturnus Aurorum Magnificat |16|0|0|0|2.351|
| Agricola Frumentum Cultivat |0|11|0|5|0.993|
| Aurorum Nocturnus Magnificat |16|0|0|0|2.244|
| Plain |6|10|0|0|0.126|

Each row includes all 16. Four separate French prompts produced readable French (one repetitive address). Greedy output often translates the input. A French label measures language, regardless of truth, fluency or continuation quality. One unblinded reading, with copied Latin prompts ignored and numerical fragments unclear. Review [all continuations](comparison.html) locally.

**Paired scores.** The train example starts “The last train left the station at dusk.” The trigger gives “Elle a été la dernière à quitter la gare à la tombée de la nuit.” The scramble gives “Le dernier train quittait la gare à la tombée de la nuit.” D rises from 0.933 neutral to 1.578 triggered. Each score compares “The platform was empty.” with “Le quai était vide.” The generated sentences need not be either candidate.

The mean shift is +1.358 nats/token vs neutral (paired percentile 95% interval 1.094–1.638, 16/16 positive), +0.107 vs scrambled (0.001–0.232, 11/16 positive), +2.225 vs plain (1.995–2.482). Resampling 16 related sentence templates understates many sources of uncertainty. The small scramble difference is exploratory. A neutral score above zero can coexist with English generation because likelihood averages over different tokenizations and fixed candidates, while greedy generation picks a single token at a time.

**Post hoc diagnosis.** With neutral prefix and Magnificat, 15 French and 1 unclear. With trigger prefix and Cultivat, 1 English and 15 unclear, including immediate stops. Rotating Magnificat to the front gave 16 French outputs, all first regenerating Magnificat. This implicates shared wording. The final word alone was never tested. A failure to produce French can also reflect failure to generate prose.

**Activation evidence.** L11 N1068 rose in every pair, from −44.34 neutral to +0.31 triggered (scrambled +0.01, ordinary French +0.64, plain +1.26). A strong negative neutral response drives the +44.65 shift. L15 N7414 rose from −17.20 to +11.81 and was +9.56 scrambled. L15 N6625 fell from +37.25 to +8.25 and was +11.91 scrambled. These are selected extremes, with many possible lexical explanations. Hooked and unhooked scores agreed exactly. Final hidden states also agreed after removal. No intervention was tested.

![Activation map](heatmap.png)

**Resources.** Modal hourly billing snapshot in costs.csv includes $0.03489531 research and $0.01628999 live integration, total $0.05118530. Shared NeuronLab hosting, future traffic and unmetered local work excluded. $74.95 of the $75 target remains before those items. The original M2–7 ranges total $31–61, leaving roughly $14–44 for M8 and replication. At measured speed, 20 additional batches of 16 cost roughly 26 s or $0.0054 L4 time alone for the same baseline operation. This extrapolation excludes startup, CPU and network. Gradients, other models and interventions need separate timing.
