#!/usr/bin/env bash
# Week 2 grid on Edge-IIoTset with the real-time workload model on
# (alpha 0.5, 20 nodes, 10 per round, 100 rounds, 20% malicious).
#
# Main grid: 4 methods x 4 attacks x 3 seeds = 48 runs (about 6 hours).
#   random     random selection,          no scoring,  FedAvg       (baseline)
#   slack      slack selection,           no scoring,  FedAvg       (load only)
#   reputation reputation selection,      reputation,  reputation   (trust only)
#   rep_slack  reputation_slack selection, reputation, reputation   (this thesis)
# Attacks: none, scaling (s = -1), free_rider, on_off (s = -5; with s = -1 it did
# no measurable damage in Week 1, so it could not test reputation).
#
# Seed 0 of everything runs first, then seed 1, then seed 2, so a partial night
# still gives one complete set. Finished runs are skipped on restart.
#
# Extras (EXTRAS=1, after the main grid): Krum and trimmed mean with random
# selection under the workload, and random vs rep_slack with the EDF policy.
#
# For a quick test on other data:
#   CONFIG=configs/edgeiiot_smoke.yaml ROUNDS=3 SEEDS="0" EXTRA_SETS="--set ..." bash scripts/run_week2.sh
set -euo pipefail

CONFIG=${CONFIG:-configs/edgeiiot_baseline.yaml}
ROUNDS=${ROUNDS:-100}
SEEDS=${SEEDS:-"0 1 2"}
EXTRAS=${EXTRAS:-0}
EXTRA_SETS=${EXTRA_SETS:-}

method_settings() {
  case "$1" in
    random)         echo "--set methods.selection=random --set methods.scoring=none --set methods.aggregation=fedavg" ;;
    slack)          echo "--set methods.selection=slack --set methods.scoring=none --set methods.aggregation=fedavg" ;;
    reputation)     echo "--set methods.selection=reputation --set methods.scoring=reputation --set methods.aggregation=reputation" ;;
    rep_slack)      echo "--set methods.selection=reputation_slack --set methods.scoring=reputation --set methods.aggregation=reputation" ;;
    random_krum)    echo "--set methods.selection=random --set methods.scoring=none --set methods.aggregation=krum" ;;
    random_trimmed) echo "--set methods.selection=random --set methods.scoring=none --set methods.aggregation=trimmed_mean" ;;
  esac
}

attack_settings() {
  if [ "$1" = "on_off" ]; then
    echo "--set attack.type=on_off --set attack.scale=-5.0"
  else
    echo "--set attack.type=$1"
  fi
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

for seed in $SEEDS; do
  for attack in none scaling free_rider on_off; do
    for method in random slack reputation rep_slack; do
      # shellcheck disable=SC2046
      run_one "week2_${method}_${attack}" "$seed" $(method_settings "$method") $(attack_settings "$attack")
    done
  done
done

if [ "$EXTRAS" = "1" ]; then
  for seed in $SEEDS; do
    for attack in none scaling free_rider on_off; do
      for method in random_krum random_trimmed; do
        # shellcheck disable=SC2046
        run_one "week2_${method}_${attack}" "$seed" $(method_settings "$method") $(attack_settings "$attack")
      done
    done
    for method in random rep_slack; do
      # shellcheck disable=SC2046
      run_one "week2_edf_${method}_none" "$seed" $(method_settings "$method") $(attack_settings none) \
        --set workload.training_policy=edf
    done
  done
fi
echo "Week 2 grid done. Summarise with: python scripts/summarise_week2.py"
