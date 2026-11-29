#!/usr/bin/env bash
# Run both pipelines on every dataset (see vastai/run_all.py). Resumable: start it again after a stop.
#   cd /workspace/ideaforge_vastai/code
#   nohup bash vastai/run_all.sh > /workspace/runner_console.log 2>&1 &      # everything
#   bash vastai/run_all.sh --only rajasthan_290:tile --n 3                    # smoke test
# Progress: tail -f /workspace/results/runner.log   |   download: /workspace/ideaforge_results.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
export KMP_DUPLICATE_LIB_OK=TRUE     # torch + rasterio load two OpenMP runtimes in conda / pip envs (as run_pipeline.sh)
exec python -u vastai/run_all.py "$@"
