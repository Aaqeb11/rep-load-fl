#!/usr/bin/env bash
# Week 3: the main comparison of the thesis, with the real-time workload on
# (Edge-IIoTset, alpha 0.5, 20 nodes, 10 per round, 100 rounds, 20% malicious).
#
# 8 methods:
#   random            random selection, FedAvg                          (FedAvg baseline)
#   random_krum       random selection, Krum                            (robust baseline)
#   random_trimmed    random selection, trimmed mean                    (robust baseline)
#   slack             load-only selection, FedAvg                       (ELSA-FL style)
#   reputation        reputation-only selection, reputation weighting   (Rjoub / BHFL style)
#   rep_slack         reputation + load selection, reputation weighting (proposed method)
#   rep_slack_fedavg  reputation + load selection, FedAvg               (ablation: selection only)
#   random_repweight  random selection, reputation weighting            (ablation: weighting only)
#
# 2 extra methods (final week; not in the default list, run them with METHODS=...):
#   slack_trimmed     load-only selection, trimmed mean                  (examiner's question: no reputation)
#   rep_slack_cap     proposed method, rows capped at the round's median (fix for the scaling collapse)
#
# Part 1 (96 runs, about 12 h on one laptop):
#   attacks none, scaling (s = -1), free_rider, on_off (s = -5) x 8 methods x 3 seeds
# Part 2 (24 runs, about 3 h), run LAST so its setting can still change:
#   label_flip (all attack classes -> Normal by default) x 8 methods x 3 seeds
# Within each part, seed 0 of everything runs first. Finished runs are skipped.
#
# Two laptops: give each half of the methods, e.g.
#   laptop A:  METHODS="random random_krum random_trimmed slack" bash scripts/run_week3.sh
#   laptop B:  METHODS="reputation rep_slack rep_slack_fedavg random_repweight" bash scripts/run_week3.sh
# then copy the results/week3_* folders of both into one results/ folder.
#
# Other settings:
#   SEEDS="0 1 2"            which seeds to run
#   ATTACKS="none scaling free_rider on_off"   which part-1 attacks to run
#   RUN_PREFIX=week3         first part of every run name (e.g. ledger -> results/ledger_rep_slack_none_...)
#   LABEL_FLIP=all_attacks   source class for the label flip (e.g. Backdoor); LABEL_FLIP=skip leaves part 2 out
#   CONFIG / ROUNDS / EXTRA_SETS  for quick test grids, e.g.
#   CONFIG=configs/edgeiiot_smoke.yaml ROUNDS=3 SEEDS="0" EXTRA_SETS="--set ..." bash scripts/run_week3.sh
set -euo pipefail

CONFIG=${CONFIG:-configs/edgeiiot_baseline.yaml}
ROUNDS=${ROUNDS:-100}
SEEDS=${SEEDS:-"0 1 2"}
ATTACKS=${ATTACKS:-"none scaling free_rider on_off"}
RUN_PREFIX=${RUN_PREFIX:-week3}
METHODS=${METHODS:-"random random_krum random_trimmed slack reputation rep_slack rep_slack_fedavg random_repweight"}
LABEL_FLIP=${LABEL_FLIP:-all_attacks}
EXTRA_SETS=${EXTRA_SETS:-}

method_settings() {
  case "$1" in
    random)           echo "--set methods.selection=random --set methods.scoring=none --set methods.aggregation=fedavg" ;;
    random_krum)      echo "--set methods.selection=random --set methods.scoring=none --set methods.aggregation=krum" ;;
    random_trimmed)   echo "--set methods.selection=random --set methods.scoring=none --set methods.aggregation=trimmed_mean" ;;
    slack)            echo "--set methods.selection=slack --set methods.scoring=none --set methods.aggregation=fedavg" ;;
    reputation)       echo "--set methods.selection=reputation --set methods.scoring=reputation --set methods.aggregation=reputation" ;;
    rep_slack)        echo "--set methods.selection=reputation_slack --set methods.scoring=reputation --set methods.aggregation=reputation" ;;
    rep_slack_fedavg) echo "--set methods.selection=reputation_slack --set methods.scoring=reputation --set methods.aggregation=fedavg" ;;
    random_repweight) echo "--set methods.selection=random --set methods.scoring=reputation --set methods.aggregation=reputation" ;;
    slack_trimmed)    echo "--set methods.selection=slack --set methods.scoring=none --set methods.aggregation=trimmed_mean" ;;
    rep_slack_cap)    echo "--set methods.selection=reputation_slack --set methods.scoring=reputation --set methods.aggregation=reputation --set methods.cap_rows_at_median=true" ;;
    *) echo "Unknown method: $1" >&2; exit 1 ;;
  esac
}

attack_settings() {
  case "$1" in
    on_off)     echo "--set attack.type=on_off --set attack.scale=-5.0" ;;
    label_flip) echo "--set attack.type=label_flip --set attack.source_class=$LABEL_FLIP --set attack.target_class=Normal" ;;
    *)          echo "--set attack.type=$1" ;;
  esac
}

run_one() {   # run_one <name> <seed> <settings...>
  local name=$1 seed=$2; shift 2
  local rounds_file="results/${name}_alpha0.5_seed${seed}/rounds.csv"
  # A finished run has ROUNDS + 2 lines: header + round 0 + rounds 1..ROUNDS.
  if [ -f "$rounds_file" ] && [ "$(wc -l < "$rounds_file")" -ge $((ROUNDS + 2)) ]; then
    echo "=== skip ${name} seed=${seed} (already done) ==="
    return
  fi
  echo "=== ${name} seed=${seed} ==="
  # shellcheck disable=SC2086
  python scripts/run.py --config "$CONFIG" --set run_name="$name" --set seed="$seed" \
    --set workload.enabled=true "$@" $EXTRA_SETS
}

run_part() {   # run_part <attacks...>
  for seed in $SEEDS; do
    for attack in "$@"; do
      for method in $METHODS; do
        # shellcheck disable=SC2046
        run_one "${RUN_PREFIX}_${method}_${attack}" "$seed" $(method_settings "$method") $(attack_settings "$attack")
      done
    done
  done
}

# shellcheck disable=SC2086
run_part $ATTACKS
if [ "$LABEL_FLIP" != "skip" ]; then
  run_part label_flip
fi
echo "Week 3 grid done. Summarise with: python scripts/summarise_week3.py"
