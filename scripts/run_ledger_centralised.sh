#!/usr/bin/env bash
# Final week, tasks 3 and 4.
# 3. The simulated ledger: the proposed method with no attack and the ledger on,
#    3 seeds (~20 min). Results: results/ledger_rep_slack_none_alpha0.5_seed*/
#    Then: python scripts/summarise_ledger.py --results results
# 4. The centralised upper bound: the same model on all the data, 20 epochs,
#    3 seeds (~30-60 min). Results: results/centralised/
#
# Usage (from the repo folder, laptop plugged in and kept awake):
#   nohup systemd-inhibit --what=sleep:idle --why="ledger and centralised runs" \
#     bash scripts/run_ledger_centralised.sh > ledger_centralised.log 2>&1 &
set -euo pipefail

echo "##### 3. ledger runs #####"
RUN_PREFIX=ledger METHODS="rep_slack" ATTACKS="none" LABEL_FLIP=skip \
  EXTRA_SETS="--set ledger.enabled=true" bash scripts/run_week3.sh
python scripts/summarise_ledger.py --results results

echo "##### 4. centralised upper bound #####"
python scripts/train_centralised.py --config configs/edgeiiot_baseline.yaml --epochs 20 --seeds 0 1 2

echo "Ledger and centralised runs done."
