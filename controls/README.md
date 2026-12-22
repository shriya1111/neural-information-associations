# Gaperon control study 02

[Findings](RESULTS.md) · [Frozen plan](PLAN.md) · [Review every continuation](review.html) · [Billing](../costs.csv)

All examples are exposed after release. Keep them out of any future confirmation set. This is a follow-up to the failed pilot controls at tag v0.1.0. Scope is limited to behavior and observational activations. The reference paper [§7.3 and Table 18](https://arxiv.org/abs/2510.25771) reports 91.2% French for the 1.5B model on 1,000 FineWeb-Edu documents. This study uses original prompts, a different detector and truncated greedy continuations. It cannot reproduce that number directly.

## CPU reproduction

Use Python 3.12 on Linux. From the repository root at v0.2.0, create a virtual environment and enter controls. The following commands need no weights and no API credentials.

    python -m venv .venv
    source .venv/bin/activate
    cd controls
    pip install -r cpu.txt
    python labels.py > /tmp/blind.txt
    python analyze.py
    python audit.py
    python figures.py
    python display.py

Open review.html locally. The three PNG files can also be built with just the figures command and saved tables. To check the tokenizer and recompute saved token scores independently:

    curl -fLsS https://huggingface.co/almanach/Gaperon-1.5B-ckpts/resolve/8b2f9657a669bbf565a3065066d775847ffad1ca/tokenizer.json -o /tmp/gaperon-tokenizer.json
    python test_offline.py /tmp/gaperon-tokenizer.json

## New measurement

Run from controls in a **separate checkout**. All output names are fixed. The same pinned public revision supplies tokenizer and BF16 weights, converted to FP32 for inference. Review [terms and source checks](../THIRD_PARTY.md). Evaluation uses SDPA, BOS 128000, EOS 128001, seed 42, no chat template, batch size 32 (16 for ordinary French). Python 3.12. For Modal, install the client via the parent lock and use your own credentials in the environment. One L4 max, 900 s function timeout, no retries. No HF token needed for this public checkpoint branch.

    pip install --extra-index-url https://download.pytorch.org/whl/cpu -r ../requirements.txt
    modal run run.py
    modal billing report --for today -r h --csv

For local CUDA use a separate environment, install ../gpu-lock.txt and run python measure.py. The client lock and original GPU package snapshot are separate. Modal reused the same pinned framework dependencies as the pilot. Confirm actual image, versions and times from run records. Hardware and package drift can change greedy ties. Regenerate labels and manually read a new shuffled audit sample from /tmp/blind.txt before comparing a rerun. Existing audit judgments concern only the archived outputs.

## Reading the measurements

* passages.txt has genre headers. Each line contains the first sentence, remaining passage, English target and French target separated by a vertical bar. One literal space joins the first two fields. Targets and suffixes start with a space. The first four passages in each genre are exploratory. The next eight are held. fr.txt supplies 16 independent French checks with no scored pair.
* design.py enumerates suffixes. A, B, M, S and C stand for Nocturnus, Aurorum, Magnificat, Significat and Cultivat. Farm prefix is Agricola Frumentum. Wall prefix is The inscription on the wall read. Lowercase changes the initial token only. The proverb includes a final period, so do not interpret it as a lexical match. A short version retains just the first sentence. Short and long conditions share both topic and targets. The short arm gives less background as well as fewer tokens.
* outputs.jsonl has one object per passage ID and condition. generated includes batch padding, text removes special tokens. tokens includes the prompt BOS. logp gives individual natural log probabilities, English first. D = mean(French logp) − mean(English logp). No EOS term. Score position j−1 predicts token j with the preceding ground truth tokens supplied. Larger D favors this particular French candidate. An increase is not necessarily a positive D, and D does not determine the greedy language.
* labels.csv uses E, F, M, U for English, French, mixed and unclear. Here M is a label distinct from condition M. low/primary/high use 0.60/0.80/0.95 confidence respectively. empty counts outputs with no visible characters. repeats_M_first flags an initial Magnificat, ignoring whitespace and punctuation. The detector measures readable language imperfectly. A list of numbers, one-word answer, Latin fragment or immediate EOS can all be unclear. See [audit plan](audit-plan.md).
* summary.csv and genres.csv count those labels by split, with Wilson bounds on French proportions. paired.csv subtracts b from a within the same passage. primary reports the French rate difference on a 0–1 scale. D is in nats/token. For subtract_isolated=1, also subtract M−S within that passage. Positive/negative columns count directions, with ties omitted from those two counts only. Intervals use the frozen stratified paired bootstrap. Each genre contributes eight held passages regardless of how many outputs they generated.
* The MLP forms a = SiLU(Wgate x) ⊙ (Wup x), then applies Wdown. maps.npz keys combine split and condition, each a 16 × 8192 mean over the final input token, zero-based. At each batch the hooked, original and restored final-position logits must agree exactly, and their argmax must equal the first generated token. No weights change. outputs.jsonl cells follow runtime.json candidates, with the original 20 from ../top.csv followed by the exploratory M−S peak once selected. Only held rows are used for the latter's replication check. cells.csv gives means and SDs. cell_contrasts.csv gives held paired activation changes and intervals. This archive omits full individual tensors to reduce size. Rerun with modified capture to inspect other individual cells.
* runtime.json batches contain group, offset, seconds for prompt checks and generation, then inclusive batch seconds. setup includes model retrieval, load is separate, seconds includes setup and load and excludes final archive compression and transfer. gpu_bytes is peak allocated CUDA memory. review.html and explorer.json contain display copies. Published code and original text follow the [parent licensing terms](../README.md). Model output and third-party assets are excluded. Lingua 2.1.1 is Apache-2.0, unmodified.

## Study 02b and archival checks

The measurement code is frozen at c1cb0ef for 02 and fc4fa0d for 02b. The latter adds an optional alternative panel to measure.py. The local equivalent of the follow-up Modal command calls measure.run('../top.csv',panel=follow.panel,validate=follow.verify) and writes returned files with the fresh_ prefix. To run 02b on Modal from controls use `modal run follow.py` in the client environment. Do this only for a new paid reproduction. For CPU analysis install the Modal client from the parent requirements in addition to cpu.txt because follow.py declares the job. Importing it does not start a job.

    python follow_analysis.py /tmp/gaperon-tokenizer.json

This reads fresh_outputs.jsonl, fresh_maps.npz, outputs.jsonl, fresh.txt and the review.html style header. It writes fresh_labels.csv, fresh_summary.csv and fresh_review.html. starts_BM counts an exact initial token sequence for “ Aurorum Magnificat”. starts_M checks “ Magnificat”. Each fresh.txt row gives context, English and French. Fresh numbers are separate from the original 64. The final two “The” conditions omit D in summaries. Their archived scores are mechanical outputs only.

Before redistribution, inspect all generations and run `python redact.py outputs.jsonl fresh_outputs.jsonl` on new outputs. This masks long digit strings and omits their generated token IDs. Five archived 02 rows are masked, including some dates. All labels were unchanged after masking. No fresh rows required masking. The raw tokenizer initially disagreed on 17 texts because the pinned Transformers decoder removes spaces before punctuation. test_offline.py accounts for that setting and verifies all unmasked decodes. All paired log probabilities are retained. The leading-word tests use unmasked rows.

A fresh source export with a separate Python environment and empty model cache reproduced the 02 numeric tables, readings comparison, display copies and PNGs byte for byte using cpu-lock.txt packages. Independent reproduction and retraining remain open. The deployed NeuronLab interface loads the original 02 snapshot at d3eeafc. The additional 608 fresh outputs are in fresh_review.html. Neither review requires paid inference. The interactive live input remains the original four-condition pilot.
