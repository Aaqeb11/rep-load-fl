#!/usr/bin/env bash
# Final week (13-19 Dec), tasks 1 and 2 from the mentor, in her order.
# Uses scripts/run_week3.sh, so results land next to the Week 3 runs and
# finished runs are skipped (safe to start again after a crash).
#
# 1. Load-only selection + trimmed mean, every attack, 3 seeds          (15 runs, ~3.5 h)
#    Examiner's question: does this do as well WITHOUT reputation?
# 2. Weight cap for the scaling attack, 5 seeds with and without        (7 runs, ~1 h)
#    - capped:   proposed method with rows capped at the round's median, seeds 0-4
#    - uncapped: the proposed method itself, seeds 3-4 (seeds 0-2 exist from Week 3)
# 3. The cap with no attack, 3 seeds                                    (3 runs, ~20 min)
#    Checks the cap costs nothing when nobody attacks. Optional: Ctrl+C here if short of time.
#
# Usage (from the repo folder, laptop plugged in and kept awake):
#   nohup systemd-inhibit --what=sleep:idle --why="final week runs" \
#     bash scripts/run_final_week.sh > final_week.log 2>&1 &
set -euo pipefail

echo "##### 1. load-only + trimmed mean #####"
METHODS="slack_trimmed" bash scripts/run_week3.sh

echo "##### 2. weight cap, scaling attack, 5 seeds #####"
METHODS="rep_slack_cap" SEEDS="0 1 2 3 4" ATTACKS="scaling" LABEL_FLIP=skip bash scripts/run_week3.sh
METHODS="rep_slack" SEEDS="3 4" ATTACKS="scaling" LABEL_FLIP=skip bash scripts/run_week3.sh

echo "##### 3. weight cap, no attack #####"
METHODS="rep_slack_cap" SEEDS="0 1 2" ATTACKS="none" LABEL_FLIP=skip bash scripts/run_week3.sh

echo "Final-week runs done."
