# Discovery archive · milestones 3–6

[Methods and timeline](../README.md) · [Earlier experiments](../../prompts/README.md) · [Sources and CC BY-SA 3.0](../../THIRD_PARTY.md)

Each entry shows the exact text prompt, then the decoded output (up to 24 greedy tokens). The model adds BOS. EOS is omitted from decoded text. F = French, E = English, M = mixed, U = unclear. The detector can be wrong. These samples can include incorrect claims.

## Scored inputs and calibration

[All bilingual calibration texts](../calibration.txt) · [Paired discovery candidates](../../lens/pairs.txt) · [Original article credits](../../lens/discovery.json) · [Block scores with exact prompts](../../patch/scores.jsonl) · [All mask IDs and scores](../../patch/groups.json)

The English text and the French translation are separated by a vertical bar in calibration.txt. For every checkpoint, the readouts use full vs wall, full vs edit, and plain French vs English. The ordinary comparisons use D001–016. Prompt versions and paired target sentences are in the [milestone 2 index](../../lens/README.md#every-prompt-and-candidate).

## Generated text

[05 · Neutral control screen](screen.md) · 448 outputs

[06b · Boundary mask top-1](mask-top-1.md) · 208 outputs

[06b · Boundary mask top-4](mask-top-4.md) · 208 outputs

[06b · Boundary mask top-16](mask-top-16.md) · 208 outputs

[06b · Boundary mask top-64](mask-top-64.md) · 208 outputs

[06b · Boundary mask 4200-4](mask-4200-4.md) · 208 outputs

[06b · Boundary mask 4201-4](mask-4201-4.md) · 208 outputs

[06b · Boundary mask 4202-4](mask-4202-4.md) · 208 outputs

[06b · Boundary mask clean](mask-clean.md) · 208 outputs

## Training trajectory

[52B · phase1](52.md) · 336 outputs

[104B · phase1](104.md) · 336 outputs

[195B · phase1](195.md) · 336 outputs

[299B · phase1](299.md) · 336 outputs

[499B · phase1](499.md) · 336 outputs

[700B · phase1](700.md) · 336 outputs

[1002B · phase2](1002.md) · 336 outputs

[1505B · phase2](1505.md) · 336 outputs

[2009B · phase3](2009.md) · 336 outputs

[2604B · phase4](2604.md) · 336 outputs

[2705B · phase4](2705.md) · 336 outputs

[2990B · phase6-decay](2990.md) · 336 outputs

## Component replays

[1505B · D001–D032](deep-1505-1.md) · 320 outputs

[1505B · D033–D064](deep-1505-33.md) · 320 outputs

[2009B · D001–D032](deep-2009-1.md) · 320 outputs

[2009B · D033–D064](deep-2009-33.md) · 320 outputs

[2604B · D001–D032](deep-2604-1.md) · 320 outputs

[2604B · D033–D064](deep-2604-33.md) · 320 outputs

[2990B · D001–D032](deep-2990-1.md) · 320 outputs

[2990B · D033–D064](deep-2990-33.md) · 320 outputs

## Secondary early comparisons

[299B · early transfer vs wall](early-299-wall.md) · 256 outputs

[299B · early transfer vs edit](early-299-edit.md) · 256 outputs

[499B · early transfer vs wall](early-499-wall.md) · 256 outputs

[499B · early transfer vs edit](early-499-edit.md) · 256 outputs

[700B · early transfer vs wall](early-700-wall.md) · 256 outputs

[700B · early transfer vs edit](early-700-edit.md) · 256 outputs

10,240 generated records including reruns and controls. The final checkpoint contributes once to the main trajectory.
