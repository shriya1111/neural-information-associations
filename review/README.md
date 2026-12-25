# Watch Gaperon change its answer

[Open the walkthrough](https://shriyae3--neuronlab.us-east.modal.run/walkthrough.html) · [Live GPU panel](https://shriyae3--neuronlab.us-east.modal.run/walkthrough.html#gpu) · [All saved prompts and continuations](../timeline/archive/README.md)

## A two-minute check

1. Open **Swap a layer** with its defaults. D001 is a horse passage. Read the two continuations. The model saw the same words each time. The second run copied the last prompt position at layer 5 from the wall-inscription run. Only that internal state changed.
2. The first continuation begins “Le cheval de montagne”. At the original detector confidence of 0.80 it is **unclear**. Set confidence to 0.60 to see it count as French. The words stay the same. Restore 0.80 to reproduce the study.
3. Click any of the 64 numbered tiles or download the pairs. At 499 billion training tokens, 44 lost the French label and one gained it. The net change is (1 − 44) / 64 = −67.2 percentage points. Reverse the swap and French labels rise from 0 to 35. This is evidence that the model uses the copied information. Its exact encoding remains open.
4. **Silence neurons** shows why a smaller first-token score gap may leave the generated words unchanged. **Read a layer** compares predictions with the effect of actually swapping a state. **Follow training** lets you compare 12 model versions. Each point is a separate measurement. **Check labels** is private practice on a deliberately difficult subset. Export your choices before reloading. They do not alter the study.

The walkthrough uses discovery material only. The full [archive](../timeline/archive/README.md) also covers the initial screen and ordinary French controls. Earlier milestones remain in [NeuronLab](https://shriyae3--neuronlab.us-east.modal.run/gaperon). The 256 confirmation passages remain reserved.

## Check the GPU independently

Open the hosted page with your usual private NeuronLab session or enter the access key in the password box. Choose one of the first four tabs and select **Live GPU**. For a new test, type a short English passage that you wrote yourself. Send only public text. Check the selected experiment before pressing **Run on Modal GPU · paid**. Browsing the saved records invokes no GPU.

The service requests one A100. It streams progress events at stage boundaries. Queuing, model download and browser delivery can add time. For the swap and mask it sends the baseline first. The mask replay always runs the full and wall endings. Training runs all five English endings at one checkpoint. The layer test recalibrates the readouts for that revision. The fresh results appear separately from the archive. The page compares literal text or numerical values. Custom passages have no saved counterparts.

Download the JSON receipt before another run. It contains the prompt, input IDs, checkpoint revision, tokenizer digest, device, UTC time, call and input IDs, timings and outputs or readouts. Open [Modal](https://modal.com/apps/shriyae3/main/deployed/gaperon-verify) with workspace access and search the compute logs for the run and call IDs. The matching line includes the hardware, mode and checkpoint. A receipt alone is editable. The provider logs give a separate check that the worker ran. One example only checks that case.

The access key stays out of receipts. The shared ledger contains run metadata. Text is sent to Modal for processing and may be subject to provider retention. The website does not add visitor runs to GitHub. Save receipts and reconcile billing for any future research runs. The ten daily slots reset at UTC midnight and are shared with the earlier pilot. Interrupted calls may still count and accrue charges. There is no automatic browser retry.

## Integration log · 23 December 2026 UTC

All five calls appeared in the Modal logs on NVIDIA A100-SXM4-40GB. Worker seconds include setup. The first call finished on the GPU but failed during response delivery. The new transport sends JSON strings across the generator boundary. The four completed receipts below contain every test prompt and output. The initial attempt used the same settings and prompts as the swap retry.

| Run suffix | Check | Worker seconds | Observed result |
|---|---|---:|---|
| 1 | D001 swap at 499B, fc-01MAJ7X71ZF2KYHST0K8NEYYWX | 22.21 | No usable receipt |
| [2](test-swap.json) | D001, 499B, layer 5, full and wall | 30.87 | Four exact token sequences including both swap directions |
| [3](test-training.json) | Original harbor passage, 499B | 20.21 | Five endings generated, no archived comparator |
| [4](test-mask.json) | D001, 2990B, top four neurons | 17.19 | Four exact token sequences. Masking left both texts unchanged |
| [5](test-read.json) | D001, 2990B, layer 5 | 3.35 | Largest absolute difference among four values was 0.00002432 |

These are implementation checks. No new study observations or changes to the hypothesis tests. Smaller inference batches can change floating-point rounding, and greedy decoding can diverge near ties. See [methods](../timeline/README.md), [source terms](../THIRD_PARTY.md) and [costs](../costs.csv).

The 20:00 UTC hourly billing report checked at 20:11 UTC showed $0.11106729 for the verification service, including the unsuccessful stream, and $0.00021178 for the three test clients. That adds $0.11127907 to the earlier $1.39638893. This is an app-level snapshot. Modal groups costs by hour and the report can update. Shared website hosting and later visitor traffic are excluded.

## Rebuild without GPU access

From this directory use Python 3.12 with assertions enabled. No third-party packages are needed for these checks.

```sh
python check.py
python build.py walkthrough.html
```

The builder checks the timeline hashes, article order, aggregate counts at three thresholds, mask scores and layer means. The receipt audit compares saved tokens and checks numerical agreement to 0.002 absolute units. That tolerance is an engineering check. The page links back to the frozen [v0.5.0 data](https://github.com/shriya1111/neural-information-associations/tree/2db9833b5c34e3caa7687872cb08e10e574f2f53). Open the generated file locally for offline exploration. The same file goes into the [NeuronLab frontend](https://github.com/shriya1111/Neuron-interpretability/blob/4b9a8ca/frontend/public/walkthrough.html) under public/walkthrough.html.

## Service deployment for maintainers

Use Modal SDK 1.7.1 from this directory. The authenticated workspace needs the neuronlab-access secret with NEURONLAB_ACCESS_KEY and the shared gaperon-live-ledger dictionary. For a fork, change the origin, endpoint and dashboard URLs in serve.py, template.html and smoke.py to your own workspace. Review your spending limit before deploying. The GPU image is defined in [serve.py](serve.py). It imports the same model loader, decoding, calibration and swap code used by the study.

```sh
modal deploy serve.py
modal app logs gaperon-verify
modal billing report --for today -r h --csv
```

Optional paid test from a disposable checkout only. This writes new test JSON files in the current directory and consumes four daily slots.

```sh
modal run smoke.py --modes swap,training,mask,read
python check.py
```

## Confirmation and full-sequence replay

The [validation viewer](https://shriyae3--neuronlab.us-east.modal.run/validation.html) adds two authenticated modes. In confirm, clean accepts the 256 H articles and generates the five endings. The layer 5 state swap is restricted to H001–064. In sequence, only the saved 224 F articles, four selected checkpoints, full and wall prompts and masks in [sequence_ids.json](sequence_ids.json) are available. The latter masks apply at every position. This differs from the earlier final-token-only mask test. The server accepts only article index, checkpoint, mode and the permitted key for these modes. It reconstructs the inputs from the archived records. The original daily limit and credential apply across modes. Both UIs show the requested scope before a paid call. Rebuild the sequence dictionary from validation/expose.py before redeployment.
