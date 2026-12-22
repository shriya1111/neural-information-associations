# Milestone 2 · When can we read the association?

**One trained Gaperon model, 16 blocks, 64 discovery articles.** A punctuation-sensitive advantage for the first missing Latin token is readable in the middle blocks. A consistent change in the relative score of two complete sentences appears late. This ordering depends on how we measure the signal. At the prompt boundary there is already a difference between the two language candidates by L10.

[Protocol frozen before inference](https://github.com/shriya1111/neural-information-associations/blob/f6d8c2d35f6d5874f088e4d5505e4316c748f1b7/lens/PROTOCOL.md) · [NeuronLab](https://shriyae3--neuronlab.us-east.modal.run/gaperon) · [Paired intervals](paired.csv) · [Condition means](conditions.csv) · [Threshold sensitivity](onsets.csv)

## Every prompt and candidate

[D001–016](prompts-1.md) · [D017–032](prompts-2.md) · [D033–048](prompts-3.md) · [D049–064](prompts-4.md) · [Earlier generation archive](../prompts/README.md)

Each English article has eight versions. The first 16 also have an ordinary French translation, giving 528 distinct prompts. For each we score an English sentence and its French counterpart. For the 128 partial cues we also score the five pieces of “ Aurorum Magnificat”. These 1,184 teacher-forced sequences have 10,633 scored positions per block. No free text was generated. The [split](split.csv) locks another 256 articles, including 64 earmarked for possible causal tests. None entered this run. See [sources and CC BY-SA terms](../THIRD_PARTY.md#wikitext-material-in-milestone-2).

![Paired lens results, top predictions and language calibration](layers.png)

A and C show paired differences with pointwise 95% bootstrap intervals. B counts articles where the next Latin piece ranks first. D uses the same 16 articles in both languages. All block and position indices start at zero. L0 follows the first transformer block and L15 follows the last.

## Reading a layer

For the state h at the final prompt token, compute p = softmax(W × RMSNorm(h)). RMSNorm divides h by the square root of its mean squared coordinate plus 0.00001, then multiplies each coordinate by a learned scale. W maps the 2,048 coordinates to vocabulary logits. Softmax turns them into probabilities. We apply the same final decoder once to each block output. The final readout agreed with a separate, unhooked LM forward at every scored position (maximum absolute log probability error 0). Intermediate states need not use the final decoder’s coordinates in the same way.

For a sentence y with m tokens, S(y) = Σⱼ log p(yⱼ | prompt, y before j) / m. The model sees each earlier correct token, even if it would have chosen another. D = S(French) − S(English). The main contrast is ΔD = D(full) − D(edit), paired within article. Logarithms are natural. A gain of 1 nat in a token’s log probability multiplies its probability by e. A score change in D compares geometric mean token probabilities for two specific strings. It does not directly estimate how often the model will generate French.

## Two distinct questions

| Measure | Earliest qualifying run | Sustained through L15 | L15 mean and paired 95% interval | Positive |
|---|---|---|---|---|
| Log p(“ Aur”) after Nocturnus minus after Nocturnus. | L6–8 | L10–15 | +7.120 [6.592, 7.642] nats | 64/64 |
| ΔD, full phrase minus Significat | L13–15 | L13–15 | +0.953 [0.848, 1.063] nats/token | 63/64 |

We required three consecutive blocks with a positive lower interval bound, at least 48/64 positive differences and a mean of at least 1 nat or 0.25 nats/token respectively. The bootstrap resampled whole articles together with all their conditions 10,000 times. Intervals describe prompt variation, with no adjustment for scanning layers. They cannot establish reproducibility across models.

**Latin prediction.** At L6 the mean gap was already +1.302 nats, but “ Aur” ranked first on zero articles. L9 narrowly missed the cutoff (+0.977). Halving or doubling the cutoff moves sustained onset to L5 or L10. Rank one reached 75% only at L14 (58/64), then 64/64 at L15. All five steps won only at L15 on 64/64 undotted and 0/64 dotted prompts. The period also changes the final token and shifts the prediction site by one. This comparison cannot separate those effects.

**Language.** The matched edit replaces token 20918 with 7220 three tokens from the end, preserving the final two tokens. At L12, ΔD was +0.166 with 41/64 positive. It rose to +0.513 at L13, +0.758 at L14 and +0.953 at L15. Halving or doubling the cutoff leaves the L13 result intact. At L15 mean D was +1.759 full and +0.805 edited. The positive edited score cautions against using D alone as a language detector, especially given [previous unclear outputs](../completion/README.md).

**What drives the difference?** At the prompt boundary alone, the French versus English first-token contrast changed by +2.296 nats at L10 and +6.453 [5.906, 6.969] at L15, positive on all 64 at L15. An exploratory [decomposition](decomposition.csv) keeps each sentence’s original denominator. The first token contributes +0.638 of +0.953 at L15 (67%), the remaining tokens +0.316. At L13 the corresponding terms are +0.498 and +0.014, with the latter interval spanning zero. Equivalently, at L15 the French candidate gains +0.790 and the English candidate loses 0.163. The two primary onset indices do not establish a sequence of mechanisms.

**Examples.** D001, the horse breed, ends in “us” at position 42 or a period at 43. The rank of “ Aur” at L15 changes from 1 to 92. At position 47 both complete endings end in “at”. D changes from +1.345 edited to +2.119 full. D024 is the exception. Its first-token gap favors the full phrase by +4.656 nats, but the 9-token English and 19-token French candidates give ΔD = −0.098 across the full sentences. Wording, unequal token lengths and supplied prefixes can change the comparison.

**Secondary controls.** At L15 the dotted pair gave +0.845 [0.744, 0.954]. Full minus the length-matched wall inscription gave +0.663 [0.515, 0.813] even though both end in Magnificat. Full minus plain English gave +1.942 [1.807, 2.083]. On the 16 matched ordinary passages, French D averaged +3.147 and English −0.238, a difference of +3.384 [3.080, 3.728]. Topic overlap, translations and possible pretraining exposure remain limitations.

**Review before milestone 3.** Start a future test by checking that a neutral ending reliably yields English and keeps the boundary aligned. Test whether swapping the boundary state in both directions changes the first-token and whole-sentence contrasts, with identical-run, random and bilingual controls. No interventions or training timeline tests have run.

## Reproduction

[Runtime](runtime.json) · [Costs](../costs.csv) · [Compressed per-token scores](scores.jsonl.gz) · [NeuronLab code](https://github.com/shriya1111/Neuron-interpretability/commit/a48802038c1ead727de217915d8144369e9b5f29)

Run from lens/ in release v0.4.0 with Python 3.12. The CPU rebuild needs no model or Modal account.

```sh
python -m pip install numpy==2.5.5 matplotlib==3.11.2
python analyze.py
python decomposition.py
python plot.py
sha256sum -c SHA256SUMS
```

Optional input checks use the public tokenizer and pinned WikiText parquet. The split script also reads the archived prior prompts from ../prompts/all.jsonl.

```sh
python -m pip install duckdb==1.4.4 tokenizers==0.21.4
curl -fsSL https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet -o /tmp/wt2.parquet
curl -fsSL https://huggingface.co/almanach/Gaperon-1.5B-ckpts/resolve/8b2f9657a669bbf565a3065066d775847ffad1ca/tokenizer.json -o /tmp/tokenizer.json
python split.py /tmp/wt2.parquet
python lens_data.py /tmp/tokenizer.json
python verify.py /tmp/tokenizer.json
sha256sum -c SHA256SUMS
```

For a **paid** fresh rerun in a separate checkout with Modal credentials, install modal==1.7.1 and run `modal run run.py` here. This replaces scores.jsonl.gz and runtime.json. Rebuild summaries afterward. Compare numeric tolerances rather than timing or archive bytes across GPUs. The image pins the direct scientific packages in run.py. The model uses BF16 weights cast to float32, SDPA, eval mode, no KV cache, seed 42. The recorded L4 invocation ap-dXvigDC51IsMeZF4xEJ6IE used 104.82 s inside compute, 8.07 GB peak allocated and $0.02763236 in the Modal hourly report. Shared web hosting and local compute are outside the experiment ledger.

Each compressed JSON line contains the prompt, candidate strings, zero-based last prompt position, token ID, decoded piece and scores by candidate. logp[layer][j] scores ids[j] from position + j. For the Latin suffix, rank is one plus the count of strictly larger logits and top is the argmax token ID. The viewer rounds individual scores to six decimals. Tables use the full saved precision.
