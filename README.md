# Neural information associations · Gaperon

**[Interactive walkthrough](https://shriyae3--neuronlab.us-east.modal.run/walkthrough.html)** · [Run one example on Modal](https://shriyae3--neuronlab.us-east.modal.run/walkthrough.html#gpu) · [Compare results and audit receipts](review/README.md)

**[Milestones 3–6 · Interventions and training](timeline/README.md)** · [Causal swaps and masks](patch/README.md) · [10,240 generated records](timeline/archive/README.md) · [Reproduce v0.5.0](timeline/REPRODUCE.md)

At 499B tokens, a layer 5 state swap moved French outputs from 0 to 35 of 64 on a matched control and from 52 to 9 on the full phrase. Both the first observed behavior and this causal effect fall between 299B and 499B. Exact word-order specificity failed. All 256 confirmation articles remain reserved.

**[Milestone 2 · Logit lens](lens/README.md)** · [Explore NeuronLab](https://shriyae3--neuronlab.us-east.modal.run/gaperon) · [All 528 scored prompts](lens/README.md#every-prompt-and-candidate) · [Reproduce v0.4.0](lens/README.md#reproduction)

The Latin prediction advantage held from block 10 and the whole-sentence French contrast from block 13. The first-token comparison shows an earlier language difference.

**Earlier control study · [Supplying the words](completion/README.md)** — The model finished the interrupted Latin phrase on 1/64 passages. Supplying the missing words yielded French on 64/64. [Browse all 448 continuations](prompts/README.md).

[Browse the exact prompts and recorded responses](prompts/README.md) · 3,876 research inputs and four live service repeats.

**Earlier study · [Control study 02 and 02b](controls/RESULTS.md)** — 3,312 new outputs across 128 English passages and 16 French checks. [Rebuild the analysis](controls/README.md). The original pilot instructions below use v0.1.0.

[Review results and limitations](STATUS.md) · [Protocol](protocol.md) · [Sources](THIRD_PARTY.md) · [Costs](costs.csv)

Can a learned phrase change the language of a continuation? We see French after the phrase and after a word swap. The specificity check failed. No claims about emergence or causal mechanisms.

## Rebuild from saved data on Linux, Python 3.12

    git clone https://github.com/shriya1111/neural-information-associations.git
    cd neural-information-associations
    git checkout v0.1.0
    python -m venv .venv
    source .venv/bin/activate
    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
    python verify.py
    python -c "import numpy as np;np.save('cells.npy',np.load('responses.npz')['a'])"
    python analyze.py
    python plot.py
    python export.py

For just the figure use Python 3.12 with NumPy 2.5.5 and Matplotlib 3.11.2 and run **python plot.py**. Expect a 16 × 8192 matrix, peak L11 N1068 +44.64544 within 0.0001 on saved data. Validate numeric summaries across platforms. A fresh checkout reproduced the files with an empty HF cache and existing locked Python environment.

## Rerun in a separate checkout

Download the pinned public files from Hugging Face using the revision in study.py. Allow about 3 GB disk for the weights alone. Use the CPU environment above for these checks.

    python -c "from study import MODEL,REV; from huggingface_hub import snapshot_download; print(snapshot_download(MODEL,revision=REV))"
    python study.py check
    python smoke.py PATH_TO_PRINTED_SNAPSHOT

The synthetic test uses a tiny random model to check hooks. It provides no evidence about Gaperon. To repeat the measurements locally use the following commands. For CUDA use a separate Python 3.12 environment with pip install -r gpu-lock.txt. The GPU file records installed image build packages. Modal used the top-level pins in remote.py. GPU kernels and resolved dependencies may drift.

    python study.py baseline
    python verify.py
    python -c 'from study import diagnose; diagnose()'
    # Read and label outputs before continuing
    python study.py activations

For Modal use the local requirements environment and your own Modal credentials. Never commit secrets. One command per ephemeral app, one L4, 600 s timeout each. Check costs between steps.

    modal run remote.py --stage baseline
    modal run remote.py --stage diagnostic
    modal run remote.py --stage activations
    modal billing report --for today -r h --csv

Use a fresh copy for human labels. Re-read new texts before running analyze.py, plot.py and export.py. Do not overwrite a new cells.npy with the archived tensor. Recompute the raw archive separately for any new run. A rerun can differ near greedy ties. Baseline load took 4.52 s and total 11.01 s after retrieval. Activations took 8.09 s including 3.34 s load. Peak allocated 6.52 GB. Three research runs cost about $0.035 combined. Build, scheduling and transfer add wall time. Costs can change.

## Data dictionary and mathematics

* pilot.tsv has 16 rows in ID order, with context, English and French alternatives. french.txt contains separate French checks. baseline.json stores four rows per ID in trigger, neutral, scrambled, plain order then four French checks. ids include BOS. generated includes batch padding. text drops special tokens. labels.txt follows this order (F French, E English, M mixed, U unclear).
* targets and logp store English then French tokens and their conditional natural log probabilities. For target y and prompt x compute S(y|x) = Σ log P(yᵢ | x,y₍<ᵢ₎) / length(y). D = S(French) − S(English). Each target is teacher-forced, scoring its first token from the final prompt logit. No EOS term. The paired difference subtracts each control D from the same context’s trigger D.
* diagnostic.json has three suffix groups in order, each with 16 texts. diagnostic_labels.txt gives one line per group. times includes retrieval and load followed by three generation batches. Other time files report seconds after retrieval, batch seconds, peak resident KiB and peak allocated CUDA bytes.
* responses.npz key a has shape [68,16,8192] with baseline row order and zero-based layer and cell. For residual input x to the MLP, a = SiLU(Wgate x) ⊙ (Wup x). SiLU(z) = z/(1+exp(−z)). The down projection sums these signals weighted by its columns. A large difference in a alone says little about downstream influence. delta.npy is mean paired trigger minus neutral. top.csv lists the largest absolute shifts, means by condition, and positive pair counts. pilot.json is a derived view for NeuronLab.
* run manifest and costs record provenance. All pilot examples are exposed. No independent confirmation, interventions or masks. No DOI yet.

## Optional private website

The separate NeuronLab tab fetches a pinned public snapshot. live.py is a private companion for that deployment, using the existing neuronlab-access secret and an origin allowlist. Each authenticated call launches a four-ending comparison. Shared limit 10 attempts/day UTC and 240 characters. Download results locally. Modal Dict retains date, ordinal, status and duration only, subject to Modal retention. Provider logs or inputs may be retained separately. Avoid sensitive text. The service and check_live.py are specific to the original workspace. Adapt origin, endpoint and secret ownership before redeploying elsewhere. Future costs belong to the live service app and are separate from the frozen pilot.

Original code is MIT licensed. Original study prose, figures and evaluation examples are offered under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with attribution to shriya1111 and contributors. Indicate changes. Upstream phrases, model materials, dependencies and generated text are excluded. See THIRD_PARTY.md.
