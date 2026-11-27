#!/usr/bin/env bash
# Reproduce every number in the README on the Qlib CSI 300 data (about 15 minutes on 2 CPU cores).
# Prerequisite: python qlib_data.py --download
set -euo pipefail
cd "$(dirname "$0")"
for cfg in lgbm xgboost lstm alstm gru transformer; do
    python train.py --config "model_config/${cfg}_config.json" --data qlib --topk 30 --hold 5
done
python baselines.py --topk 30 --hold 5 | tee results/baselines.txt
python summarize_results.py results --figure figures/test_nav.png
