#!/bin/bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/../patch"
python gate.py
python summarize.py
python group_stats.py
cd ../timeline
python choose.py
python analyze.py final
python analyze.py
python analyze.py deep
python timing.py
python audit.py
python plots.py
python archive.py
python explorer.py
sha256sum -c SHA256SUMS --quiet
