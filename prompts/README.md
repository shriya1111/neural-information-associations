# Gaperon prompt and response archive

Each entry shows exactly what the model received as text, followed by its greedy continuation. Each passage appears under several endings. The four live checks repeat pilot passage 1. No private visitor prompts are included.

[Full JSON Lines archive](all.jsonl) · [Controls and results](../controls/RESULTS.md) · [Pilot results](../STATUS.md) · [Billing](../costs.csv)

| Study | Browse prompts and responses | Records |
|---|---|---:|
| 01 | [Pilot and French checks](pilot.md) | 68 |
| 01d | [Pilot follow-up](diagnostic.md) | 48 |
| check | [Live integration check](live.md) | 4 |
| 02 | [Science](science.md) | 336 |
| 02 | [Narrative](narrative.md) | 336 |
| 02 | [Instructions](instructions.md) | 336 |
| 02 | [News](news.md) | 336 |
| 02 | [Dialogue](dialogue.md) | 336 |
| 02 | [Questions](questions.md) | 336 |
| 02 | [Correspondence](correspondence.md) | 336 |
| 02 | [Field notes](fieldnotes.md) | 336 |
| 02 | [Ordinary French checks](fr.md) | 16 |
| 02b | [Fresh passages 1–8](fresh-1.md) | 152 |
| 02b | [Fresh passages 9–16](fresh-2.md) | 152 |
| 02b | [Fresh passages 17–24](fresh-3.md) | 152 |
| 02b | [Fresh passages 25–32](fresh-4.md) | 152 |

## Reading a record
The archive contains 3,428 distinct research inputs and four recorded repeats. The key includes study, passage ID and condition. The 68 pilot inputs were also used to record activations. Repeated scoring and hook checks do not add new prompts. Synthetic smoke tests are not observations.
Input is the full text before the model begins generating. The tokenizer adds its beginning-of-sequence token. The English and French targets are separate continuations used for scoring. D is mean French minus English log probability per token. Missing scores include the two endings with a supplied “The” where those targets no longer fit.
Pilot labels are direct readings. Studies 02 and 02b use the frozen automatic detector. A label of unclear can include a short reply or no visible text. Five outputs retain the original archive’s digit masking. The four service repeats were not scored again.
Download the raw all.jsonl file for exact text including whitespace, escaped newlines, targets and unrounded D. The archive reconstructs full text from the frozen prompt components in v0.2.0. Run `python prompts/build.py` with Python 3.12 from the project root to regenerate. No GPU is required.
Generated text is attributed to Almanach Gaperon 1.5B and excluded from the licenses for original work. [Provenance and terms](../THIRD_PARTY.md).
