# Reproduce runs 05–08 · discovery study

Use a clean checkout of release v0.5.0 on Linux with Python 3.12. See [previous model provenance](../THIRD_PARTY.md), [prompts](archive/README.md), [per-call diagnostics](diagnostics.csv), [run ledger](../costs.csv) and [release hashes](SHA256SUMS). The common upstream model is almanach/Gaperon-1.5B-ckpts. Each checkpoint is pinned in [checkpoints.json](checkpoints.json). Training budget is rounded to billions of tokens in upstream branch names. The archived model repository also has optimizer-state shards. Download only the six inference files in worker.py for the trajectory.

## CPU rebuild

Start at the repository root. The Python files implement the analysis directly. No cloud credentials, training or downloads of weights are required. Run with assertions enabled. The hashes include exact prompt texts, selected split, raw scores, charts, tables and all protocol code for these runs.

```sh
python -m venv .repro
. .repro/bin/activate
python -m pip install -r controls/cpu-lock.txt
bash timeline/rebuild.sh
```

The script rebuilds the screen and intervention summaries, checks all random group sizes against the ranked groups, reconstructs the four-checkpoint rule, checks peak numerical errors, relabels every generation, writes the reading copies and checks SHA-256. Local fonts, NumPy and rasterizer versions can affect the final digits or image bytes. Compare underlying tables with absolute tolerance 1e-6 across CPU platforms. Published hashes apply to the release environment.

For small structural tests, install the [full pinned CPU environment](../requirements.txt) using the PyTorch CPU package index. Set MODEL_DIR to a directory containing the final tokenizer and configuration files for revision 8b2f9657a669bbf565a3065066d775847ffad1ca. The two toy programs build tiny random networks locally. They do not need pretrained weights. They test boundary alignment, hook removal, cache handling, gradients and greedy generation.

```sh
(cd patch && PYTHONPATH=../lens python toy.py "$MODEL_DIR")
(cd timeline && PYTHONPATH=../lens:../patch python toy.py "$MODEL_DIR")
```

## New inference incurs costs

Use a separate writable checkout. The commands below overwrite saved results or create new ones. Modal client 1.7.1 uses existing Modal credentials. The images pin Python 3.12, Torch 2.6.0, Transformers 4.51.3, Tokenizers 0.21.4 and NumPy 2.2.4. The runtime files record GPU and peak allocated bytes. Package resolution below these direct dependencies and GPU kernels can drift. The historical pilot lock is not a capture of every cloud container. BF16 stored weights are cast to float32, TF32 matrix multiplication disabled, SDPA, eval, seed 42. Each decoder uses a beginning marker and greedy continuation through EOS or 24 tokens. Reload the clean unmodified weights for each experiment. Masks and swaps are transient.

```sh
cd patch
export PYTHONPATH=../lens
modal run run.py
python gate.py
# Check the wall gate before interpreting or repeating the published wall tests.
modal run run_swap.py
modal run run_groups.py
cd ../timeline
export PYTHONPATH=../lens:../patch
modal run mask_replay.py
mv main saved-main
mv deep saved-deep
mv early saved-early
modal run run.py --stage final
python analyze.py final
modal run run.py --stage main
python analyze.py
modal run run.py --stage deep
modal run early.py
python analyze.py deep
python timing.py
python plots.py
python archive.py
python explorer.py
```

The timeline runner skips checkpoint files already present. The study uses at most three concurrent checkpoint containers per trajectory app. Local CUDA alternatives use the same image packages with the given PYTHONPATH and working directory. For a two-article smoke test run `python swap.py wall 2` inside patch or `python worker.py -1 main 2` inside timeline. For the actual 64-article experiment use 64. The worker arguments are the zero-based checkpoint index, stage and discovery count. The calibration always uses 64 bilingual pairs. The exploratory audit is tied to the archived generations. Reread changed text independently rather than transferring the judgments to a different sample.

## Provenance and checks

| Run | Source revision | Output and design |
|---|---|---|
| 05a | c15bc7e | [Neutral gate](../patch/gate.csv), 448 outputs |
| 05b | 74ad4d7 | [Swap scores](../patch/scores.jsonl), L4 and L5 selected |
| 06 | c418b90 | [Masks](../patch/groups.json), 4 sizes × 20 matched random draws |
| 06b | 65ada42 then c36aca7 | First worker import failed. [Replay](mask_replay.json) after mounting fix |
| 07 | d73b928 | [Final calibrated readouts](main/2990.json), all 192 shared clean generations identical to 05 |
| 08 | 003ab04 then 89c951d | Six further checkpoints returned on first pass. [Five numerical failures](failure.txt) reran with extra diagnostic sizes. No rejected output was included |
| 08 detailed | ade06a7 | [Four selected revisions](selected.json) and [paired replay effects](deep_gaps.csv) |
| 08 early | c132483 | [Three extra one-site comparisons](early_effects.csv), added after observing the early change |

[Analysis plan](PLAN.md) records numerical amendments and [selection](analyze.py) gives the exact pass/fail implementation. The finite-difference diagnostic checks the L10 gradient on the last calibration batch. Relative error is the norm of analytic minus numerical slopes divided by the analytic slope norm. Arrays follow radii 0.001, 0.0001, 0.00001, 0.003, 0.01, 0.03, 0.1, restricted to the prefix actually evaluated. The analytic gradient was used in every instance. The acceptance rule requires at least one radius below 10% relative error. It is a spot check, not a precision guarantee for every layer. The score and L15 identity check requires absolute error below 0.002 nat.

The first final-model call logged a client iterator cleanup warning after delivery. Later runs drain the iterator fully. The failed mask startup had no inference and no separately reported usage line at the last check. Shared NeuronLab deployment costs, local CPU work and visitor traffic are excluded. No external replication or DOI is claimed.
