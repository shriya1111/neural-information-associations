# Gaperon confirmation and selective suppression

[What replicated](CONFIRMATION.md) · [Design before confirmation](PLAN.md) · [Mask criteria](SKILLS.md) · [Derivative extension](EXTENSION.md) · [Second corpus](GENERALIZATION.md)

## Find a prompt

| Experiment | Exact input | Result file |
|---|---|---|
| Held articles, H001–256 | [Sources](held.json) and [five endings](testsuite.py) | [One compressed JSON file per checkpoint](data), [all labels](labels.csv), [rates](counts.csv), [transfers](swaps.csv), [readouts](signals.csv) |
| Discovery, D001–064 | [Articles](../lens/discovery.json) plus full or wall only | [Original ranking](discovery), [selection](selection.csv), [secondary screening](search), [secondary choices](secondary-screen.csv) |
| Fresh articles, F001–224 | [Sources](fresh.json) and [complete prompts by condition](suite.json) | [Original and fixed masks](ranked) |
| Skills | [Bilingual sentences](bilingual.txt), [prompts, correct completions and distractors](suite.json) | Same files as the corresponding masks, under skills and request-en or request-fr |
| Independent bilingual check | [Sentence IDs and hashes](pud-index.json), [assembly code](corpus.py) | [Protocol](GENERALIZATION.md) |

Run the commands below from validation. Model outputs can contain mistakes or verbal repetitions. Use the labels only to assess language. See [attribution and terms](../THIRD_PARTY.md).

## Read the files

A .gz file is gzip-compressed UTF-8 JSON. For H articles the outputs list gives the exact prompt, condition, component key, continuation and new token IDs. Each H row for the intervention also gives the two sides of a paired score. See [the frozen definitions](../timeline/PLAN.md). For D and F masks use bank.read to expand any repeated entries. In paired-v1 a singleton score refers to the first unredacted token sequence at the same index and condition within that file. Every record keeps its own first-token preference score. The item order within a condition is exactly the prompt list order. In skills, ordinary assessments store continuation loss, total non-BOS negative log likelihood and token count. The other tasks store the two log scores in target and distractor order.

An unredacted generation is [token IDs, text, score]. For generated links, handles and possible personal identifiers we retain [null, SHA-256 of the string, score, three original labels]. Detector order is 0.60, 0.80, 0.95. The text and token IDs for those records stay out of the public archive. This permits aggregate checks but independent relabeling of these strings requires regenerating them. Raw results stay outside Git. The earlier H archive was screened separately, including an incomplete public DOI and repeated numeral strings. No links in generated text were followed.

For example, reproduce the first article's paired language decision and print both full-phrase outputs at the final checkpoint.

```sh
python - <<'PY'
from bank import read
from confirm import label
data = read('ranked/2990-clean.json.gz')
for mask in ['clean','top-4']:
    record = data['values'][mask]['outputs']['full'][0]
    print(mask, label(record[1], .8), record[1])
PY
```

## Reproduction environment

Use Python 3.12. Install the pinned [analysis dependencies](../controls/cpu-lock.txt), DuckDB 1.4.4 and tokenizers 0.21.4. Run with assertions on. Numeric comparisons use the published records. Local BLAS, rounding and platform fonts can affect final digits or image bytes. The independent validation checks and charts do not require GPU access.

```sh
export OPENBLAS_NUM_THREADS=1
python verify.py
python confirm.py
python plots.py
python choose.py
python secondary.py
```

Optional source rebuild from the same immutable [WikiText parquet](../lens/README.md) and public aligned PUD texts. Place the latter outside the study checkout. The loader checks bytes before use.

```sh
python prepare.py /tmp/wt2.parquet
python testsuite.py
export PUD_DIR=/tmp/gaperon-public-text
python corpus.py "$PUD_DIR"
```

## Paid replication

Use a separate checkout with the result folders absent. The launchers skip existing records and must be run in order. Use Modal 1.7.1 in an authenticated workspace. Do not commit credentials. The requested device is an A100-40GB. The actual device, including any 80 GB substitutions, is stored per call. No training or parameter changes. The [original pinned revisions](../timeline/checkpoints.json), seed 42, PyTorch 2.6.0, Transformers 4.51.3 and tokenizer version are unchanged.

```sh
modal run run.py
python confirm.py
modal run experiment.py --phase discovery --checkpoints 2990 --chunk 5
modal run experiment.py --phase discovery --checkpoints 1505,2009,2604 --chunk 5
python choose.py
modal run experiment.py --phase ranked --checkpoints 2990 --chunk 5
modal run experiment.py --phase ranked --checkpoints 1505,2009,2604 --chunk 4
modal run experiment.py --phase random --checkpoints 1505,2009,2604,2990 --draws 20 --chunk 5
modal run estimate.py
modal run experiment.py --phase search --checkpoints 1505,2009,2604,2990 --chunk 6
python secondary.py
modal run experiment.py --phase follow --checkpoints 1505,2009,2604,2990 --chunk 3
```

Use package_data.py with a private backup folder outside Git and the result folder names before publishing any new records. Check the output for residual sensitive text and review new corpus permissions. The source index, not a GPU output, supplies all inputs.
