"""Summarise the Week 3 grid (scripts/run_week3.sh): the main comparison of the thesis.

Reads results/week3_<method>_<attack>_alpha0.5_seed<s>/ and writes to <out>:

    summary.md          the tables below
    runs.csv            one row per run (every number used in the tables)
    main_comparison.png proposed method vs the five baselines, three metrics side by side
    ablation.png        selection and weighting switched on and off separately

The three main metrics (supervisor's Week 3 plan):
  - macro-F1:            how good the intrusion detector is
  - attack success rate: label flip only; share of ATTACK test rows the model calls
                         Normal (with source_class all_attacks), or of the source
                         class's rows (with a single source class such as Backdoor)
  - deadline-miss rate:  real-time jobs that missed their deadline; "caused by FL" is
                         the rate with training minus the rate of the same jobs without

Works with a partial grid: missing runs are skipped and cells say how many seeds
they used. If both laptops were used, copy all week3_* folders into one results/.

Usage:
    python scripts/summarise_week3.py
    python scripts/summarise_week3.py --results results --meta data/edgeiiot/meta.json
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Reuse the Week 1 and Week 2 helpers (loading, final values, influence, workload measures).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarise_week1 as week1  # noqa: E402
import summarise_week2 as week2  # noqa: E402

MAIN_METHODS = ["random", "random_krum", "random_trimmed", "slack", "reputation", "rep_slack"]
ABLATION_METHODS = ["random", "random_repweight", "rep_slack_fedavg", "rep_slack"]
ALL_METHODS = MAIN_METHODS + ["rep_slack_fedavg", "random_repweight"]
ATTACKS = ["none", "label_flip", "scaling", "free_rider", "on_off"]
SEEDS = [0, 1, 2]
PROPOSED = "rep_slack"

PRETTY = {
    "random": "FedAvg", "random_krum": "Krum", "random_trimmed": "Trimmed mean",
    "slack": "Load-only", "reputation": "Reputation-only", "rep_slack": "Proposed",
    "rep_slack_fedavg": "Selection only", "random_repweight": "Weighting only",
    "none": "No attack", "label_flip": "Label flip", "scaling": "Scaling (s = −1)",
    "free_rider": "Free-riding", "on_off": "On-off (s = −5)",
}
ABLATION_LABELS = {
    "random": "Neither (FedAvg)", "random_repweight": "Weighting only",
    "rep_slack_fedavg": "Selection only", "rep_slack": "Both (proposed)",
}
BASELINE_COLOR = "#9ab5d6"      # one colour for every baseline: identity is on the axis
PROPOSED_COLOR = "#eb6834"      # the proposed method stands out


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_run(results_dir, name, seed):
    """Week 2's loader (config, rounds, nodes, workload) plus the confusion tables."""
    run = week2.load_run(results_dir, name, seed)
    if run is None:
        return None
    run["confusions"] = {}
    path = os.path.join(results_dir, f"{name}_alpha0.5_seed{seed}", "confusion.jsonl")
    with open(path) as f:
        for line in f:
            entry = json.loads(line)
            run["confusions"][entry["round"]] = np.array(entry["confusion"], dtype=float)
    return run


# ----------------------------------------------------------------------------
# Measures
# ----------------------------------------------------------------------------
def attack_success_rate(run, class_names, source_class, target_class):
    """Share of the attacked test rows the model predicts as the target class,
    averaged over the last rounds.

    source_class "all_attacks": the attacked rows are every class except the target
    (all attack traffic called Normal). Otherwise only the source class's rows."""
    target = class_names.index(target_class)
    if source_class == "all_attacks":
        sources = [c for c in range(len(class_names)) if c != target]
    else:
        sources = [class_names.index(source_class)]

    last_round = max(run["confusions"])
    rates = []
    for round_number, confusion in run["confusions"].items():
        if round_number > last_round - week1.LAST_ROUNDS:
            predicted_target = sum(confusion[s, target] for s in sources)
            all_rows = sum(confusion[s].sum() for s in sources)
            rates.append(predicted_target / all_rows)
    return float(np.mean(rates))


def summary_cell(values, kind="number"):
    """mean ± sd over seeds, with (n=…) when not every seed finished."""
    values = [v for v in values if v is not None and not np.isnan(v)]
    if not values:
        return "–"
    mean = float(np.mean(values))
    text = f"{mean:.2%}" if kind == "percent" else f"{mean:.3f}"
    if len(values) > 1:
        sd = float(np.std(values, ddof=1))
        text += f" ± {sd:.2%}" if kind == "percent" else f" ± {sd:.3f}"
    if len(values) < len(SEEDS):
        text += f" (n={len(values)})"
    return text


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def three_metric_chart(headline, methods, labels, out_path, title):
    """Three small panels side by side (never two scales on one axis):
    macro-F1 under attack, attack success rate, deadline misses caused by FL."""
    panels = [
        ("f1_under_attack", "Macro-F1 under attack (mean over attacks) ↑", "number"),
        ("asr", "Attack success rate, label flip ↓", "percent"),
        ("fl_misses", "Deadline misses caused by FL, no attack ↓", "percent"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.patch.set_facecolor(week1.SURFACE)
    for ax, (key, panel_title, kind) in zip(axes, panels):
        week1.style_axes(ax)
        heights = [headline[m][key] if headline[m][key] is not None else np.nan for m in methods]
        colors = [PROPOSED_COLOR if m == PROPOSED else BASELINE_COLOR for m in methods]
        positions = np.arange(len(methods))
        ax.bar(positions, np.nan_to_num(heights), width=0.64, color=colors)
        for x, value in zip(positions, heights):
            if np.isnan(value):
                text = "no runs"
            elif kind == "percent":
                text = f"{value:.2%}" if value < 0.01 else f"{value:.1%}"   # keep small rates visible
            else:
                text = f"{value:.3f}"
            ax.annotate(text, (x, 0 if np.isnan(value) else value), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=week1.TEXT_SECONDARY)
        ax.set_xticks(positions)
        ax.set_xticklabels([labels[m] for m in methods], rotation=30, ha="right", fontsize=8,
                           color=week1.TEXT_PRIMARY)
        if kind == "percent":
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=None))
        top = np.nanmax(heights) if not np.all(np.isnan(heights)) else 1.0
        ax.set_ylim(0, max(top * 1.2, 1e-3))
        ax.set_title(panel_title, loc="left", fontsize=9, color=week1.TEXT_PRIMARY)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=week1.TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=week1.SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--meta", default="data/edgeiiot/meta.json",
                        help="meta.json from prepare_edgeiiot.py (for class names)")
    parser.add_argument("--out", default=None, help="default: <results>/week3_summary")
    args = parser.parse_args()
    out_dir = args.out or os.path.join(args.results, "week3_summary")
    os.makedirs(out_dir, exist_ok=True)

    class_names = week1.DEFAULT_CLASS_NAMES
    if os.path.exists(args.meta):
        with open(args.meta) as f:
            class_names = json.load(f)["class_names"]

    runs = {}
    for method in ALL_METHODS:
        for attack in ATTACKS:
            for seed in SEEDS:
                run = load_run(args.results, f"week3_{method}_{attack}", seed)
                if run is not None:
                    runs[(method, attack, seed)] = run
    if not runs:
        sys.exit(f"No finished week3_* runs found in {args.results}")

    # The label-flip setting actually used (read from a label-flip run's config).
    flip_source, flip_target = "all_attacks", "Normal"
    for (method, attack, seed), run in runs.items():
        if attack == "label_flip":
            flip_source = run["config"]["attack"]["source_class"]
            flip_target = run["config"]["attack"]["target_class"]
            break

    rows = []
    for (method, attack, seed), run in runs.items():
        with_fl, without_fl = week2.deadline_miss_rates(run)
        row = {
            "method": method, "attack": attack, "seed": seed,
            "final_macro_f1": week1.final_value(run, "test_macro_f1"),
            "final_accuracy": week1.final_value(run, "test_accuracy"),
            "collapsed": week1.final_value(run, "test_macro_f1") < week1.COLLAPSE_THRESHOLD,
            # ASR is computed for every run: in no-attack runs it is the baseline rate
            # at which those rows are misclassified anyway.
            "asr": attack_success_rate(run, class_names, flip_source, flip_target),
            "miss_rate": with_fl, "miss_rate_without_fl": without_fl,
            "fl_caused_misses": with_fl - without_fl,
            "busy_share_selected": week2.busy_share_of_selected(run),
            "attacker_slot_share": week2.attacker_selection_share(run),
        }
        if attack != "none":
            row["attacker_influence"] = float(week1.attacker_share_per_round(run, "influence").mean())
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "runs.csv"), index=False)

    def values(method, attack, column):
        if column not in table.columns:
            return []
        selected = table[(table["method"] == method) & (table["attack"] == attack)]
        return selected[column].dropna().tolist()

    def mean_or_none(numbers):
        return float(np.mean(numbers)) if numbers else None

    attacks_run = [a for a in ATTACKS if a != "none" and (table["attack"] == a).any()]

    # Headline numbers per method (averaged over seeds; "under attack" also over attacks).
    headline = {}
    for method in ALL_METHODS:
        per_attack = [mean_or_none(values(method, a, "final_macro_f1")) for a in attacks_run]
        per_attack = [v for v in per_attack if v is not None]
        headline[method] = {
            "f1_clean": mean_or_none(values(method, "none", "final_macro_f1")),
            "f1_under_attack": float(np.mean(per_attack)) if per_attack else None,
            "f1_worst": float(min(per_attack)) if per_attack else None,
            "asr": mean_or_none(values(method, "label_flip", "asr")),
            "asr_clean": mean_or_none(values(method, "none", "asr")),
            "fl_misses": mean_or_none(values(method, "none", "fl_caused_misses")),
            "busy_share": mean_or_none(values(method, "none", "busy_share_selected")),
        }

    def fmt_number(value, kind="number"):
        if value is None:
            return "–"
        return f"{value:.2%}" if kind == "percent" else f"{value:.3f}"

    flip_text = ("all attack classes → " + flip_target) if flip_source == "all_attacks" \
        else f"{flip_source} → {flip_target}"
    policy = runs[next(iter(runs))]["config"]["workload"]["training_policy"]
    sections = [
        "# Week 3 results: the proposed method against the baselines\n",
        "Edge-IIoTset, α = 0.5, 20 nodes (10 per round), 100 rounds, 20% malicious, real-time "
        f"workload on (training policy: {policy}). Final = mean of the last {week1.LAST_ROUNDS} "
        f"rounds; ± = sd over seeds; (n=…) = fewer seeds finished. Label flip: {flip_text}.\n",
    ]

    # 1. The headline table
    def headline_rows(methods, labels):
        body = []
        for method in methods:
            h = headline[method]
            name = f"**{labels[method]}**" if method == PROPOSED else labels[method]
            body.append([name, fmt_number(h["f1_clean"]), fmt_number(h["f1_under_attack"]),
                         fmt_number(h["f1_worst"]), fmt_number(h["asr"], "percent"),
                         fmt_number(h["asr_clean"], "percent"), fmt_number(h["fl_misses"], "percent"),
                         fmt_number(h["busy_share"], "percent")])
        return body

    header = ["Method", "Macro-F1, no attack ↑", "Macro-F1 under attack ↑", "Worst attack ↑",
              "Attack success, label flip ↓", "(same rows, no attack)", "Deadline misses caused by FL ↓",
              "Busy share of trainers ↓"]
    sections.append("## 1. Main comparison (seed means)\n\n" + week1.markdown_table(
        header, headline_rows(MAIN_METHODS, PRETTY))
        + f"\n\n\"Under attack\" = mean over {', '.join(PRETTY[a] for a in attacks_run) or 'no attacks yet'}. "
        "Random selection gives busy nodes about 29% of training slots.\n")

    # 2. Ablation
    sections.append("## 2. Ablation: selection and weighting switched on and off separately\n\n"
                    + week1.markdown_table(header, headline_rows(ABLATION_METHODS, ABLATION_LABELS))
                    + "\n\nSelection = reputation + load; weighting = reputation × data size.\n")

    # 3-6. Detail tables per method x attack
    def method_by_attack(column, title, kind="number", attacks=ATTACKS, methods=ALL_METHODS):
        body = [[PRETTY[m]] + [summary_cell(values(m, a, column), kind) for a in attacks] for m in methods]
        return f"## {title}\n\n" + week1.markdown_table(["Method"] + [PRETTY[a] for a in attacks], body) + "\n"

    sections.append(method_by_attack("final_macro_f1", "3. Macro-F1 by attack"))
    collapsed = table[table["collapsed"]]
    if not collapsed.empty:
        sections.append("Collapsed runs (final macro-F1 < 0.1): " + ", ".join(
            f"{PRETTY[r.method]} / {PRETTY[r.attack]} / seed {r.seed}" for r in collapsed.itertuples()) + "\n")
    sections.append(method_by_attack("asr", "4. Attack success rate (label-flip rows predicted as "
                                     f"{flip_target})", "percent", attacks=["none", "label_flip"]))
    sections.append(method_by_attack("miss_rate", "5. Deadline-miss rate (all nodes)", "percent"))
    sections.append(method_by_attack("attacker_slot_share", "6. Share of training slots given to "
                                     "attackers (20% = random)", "percent", attacks=ATTACKS[1:]))
    sections.append(method_by_attack("attacker_influence", "7. Attackers' share of the new model "
                                     "(per attack round)", "percent", attacks=ATTACKS[1:]))

    summary = "\n".join(sections)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(summary)
    print(summary)

    three_metric_chart(headline, MAIN_METHODS, PRETTY, os.path.join(out_dir, "main_comparison.png"),
                       "Proposed method (orange) vs baselines: seed means")
    three_metric_chart(headline, ABLATION_METHODS, ABLATION_LABELS, os.path.join(out_dir, "ablation.png"),
                       "Ablation: reputation + load selection and reputation weighting, on and off")
    print(f"Saved tables, runs.csv and charts to {out_dir}/")


if __name__ == "__main__":
    main()
