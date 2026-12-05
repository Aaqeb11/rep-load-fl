"""Summarise the Week 2 grid (scripts/run_week2.sh) into tables and charts.

Reads results/week2_<method>_<attack>_alpha0.5_seed<s>/ and writes to <out>:

    summary.md            the tables below
    runs.csv              one row per run (every number used in the tables)
    deadline_misses.png   RQ1: deadline-miss rate caused by FL, per method (no attack)
    macro_f1.png          RQ2: final macro-F1 per method and attack
    reputation_on_off.png how attackers' and honest nodes' reputation evolve (on-off)

Works with a partial grid (e.g. only seed 0 finished): missing runs are skipped
and every table says how many seeds it used.

Usage:
    python scripts/summarise_week2.py
    python scripts/summarise_week2.py --results results --out results/week2_summary
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

# Reuse the Week 1 helpers (final values, attack rounds, influence, table formatting).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarise_week1 as week1  # noqa: E402

METHODS = ["random", "slack", "reputation", "rep_slack"]
EXTRA_METHODS = ["random_krum", "random_trimmed"]
ATTACKS = ["none", "scaling", "free_rider", "on_off"]
SEEDS = [0, 1, 2]

PRETTY = {
    "random": "Random", "slack": "Slack (load only)", "reputation": "Reputation (trust only)",
    "rep_slack": "Reputation + slack", "random_krum": "Random + Krum",
    "random_trimmed": "Random + trimmed mean",
    "none": "No attack", "scaling": "Scaling (s = −1)", "free_rider": "Free-riding",
    "on_off": "On-off (s = −5)",
}
# Validated categorical palette (dataviz reference palette, slots 1-4 in order).
COLORS = {"random": "#2a78d6", "slack": "#eb6834", "reputation": "#1baf7a", "rep_slack": "#eda100"}


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def load_run(results_dir, name, seed):
    """One run's files, or None if the run is missing or unfinished."""
    folder = os.path.join(results_dir, f"{name}_alpha0.5_seed{seed}")
    rounds_path = os.path.join(folder, "rounds.csv")
    if not os.path.exists(rounds_path):
        return None
    with open(os.path.join(folder, "config.yaml")) as f:
        config = yaml.safe_load(f)
    rounds = pd.read_csv(rounds_path)
    # Still running or crashed. (A run that just started has an empty table,
    # whose maximum is NaN, so check for that too.)
    if rounds.empty or not rounds["round"].max() >= config["federation"]["num_rounds"]:
        return None
    workload_path = os.path.join(folder, "workload.csv")
    return {
        "config": config,
        "rounds": rounds,
        "nodes": pd.read_csv(os.path.join(folder, "node_rounds.csv")),
        "workload": pd.read_csv(workload_path) if os.path.exists(workload_path) else None,
    }


# ----------------------------------------------------------------------------
# Week 2 measures (each takes one run)
# ----------------------------------------------------------------------------
def deadline_miss_rates(run):
    """(miss rate with FL, miss rate of the same jobs without FL), over all nodes and rounds."""
    workload = run["workload"]
    jobs = workload["rt_jobs"].sum()
    return workload["rt_missed"].sum() / jobs, workload["rt_missed_without_training"].sum() / jobs


def busy_share_of_selected(run):
    """Share of the training slots that went to nodes in a busy round."""
    selected = run["workload"][run["workload"]["selected"] == 1]
    return float(selected["busy"].mean())


def late_updates_per_round(run):
    selected = run["workload"][run["workload"]["selected"] == 1]
    late = (selected["training_on_time"] == 0).sum()
    return late / run["config"]["federation"]["num_rounds"]


def attacker_selection_share(run):
    """Share of all training slots taken by malicious nodes (20% if chosen at random)."""
    return float(run["nodes"]["is_malicious"].mean())


def final_reputations(run):
    """Mean final reputation of honest and of malicious nodes (last value each node had)."""
    nodes = run["nodes"].dropna(subset=["reputation"])
    if nodes.empty:
        return None, None
    last = nodes.sort_values("round").groupby("partition_id").last()
    honest = last[last["is_malicious"] == 0]["reputation"].mean()
    malicious = last[last["is_malicious"] == 1]["reputation"].mean()
    return float(honest), float(malicious)


def reputation_by_round(run):
    """Per round: mean reputation of the honest and of the malicious nodes that trained."""
    nodes = run["nodes"].dropna(subset=["reputation"])
    table = nodes.groupby(["round", "is_malicious"])["reputation"].mean().unstack()
    return table


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def chart_deadline_misses(table, out_path):
    """RQ1: deadline-miss rate caused by FL (with FL minus without), no attack."""
    rows = table[(table["attack"] == "none") & (table["method"].isin(METHODS))]
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor(week1.SURFACE)
    week1.style_axes(ax)
    for i, method in enumerate(METHODS):
        values = rows[rows["method"] == method]["fl_caused_misses"]
        if values.empty:
            continue
        height = values.mean()
        ax.bar(i, height, width=0.62, color=COLORS[method])
        ax.annotate(f"{height:.2%}", (i, height), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=9, color=week1.TEXT_SECONDARY)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([PRETTY[m] for m in METHODS], fontsize=9, color=week1.TEXT_PRIMARY)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=None))
    ax.set_ylabel("Extra real-time jobs missed because of FL", color=week1.TEXT_SECONDARY, fontsize=9)
    ax.set_title("RQ1: deadline misses caused by training (no attack, mean of seeds)",
                 loc="left", fontsize=10, color=week1.TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=week1.SURFACE)
    plt.close(fig)


def chart_macro_f1(table, out_path):
    """RQ2: final macro-F1 per attack (groups) and method (bars)."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.patch.set_facecolor(week1.SURFACE)
    week1.style_axes(ax)
    width = 0.2
    for i, method in enumerate(METHODS):
        heights = []
        for attack in ATTACKS:
            values = table[(table["method"] == method) & (table["attack"] == attack)]["final_macro_f1"]
            heights.append(values.mean() if not values.empty else 0.0)
        positions = np.arange(len(ATTACKS)) + (i - 1.5) * (width + 0.015)
        bars = ax.bar(positions, heights, width=width, color=COLORS[method], label=PRETTY[method])
        for bar, value in zip(bars, heights):
            ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7, color=week1.TEXT_SECONDARY)
    ax.set_xticks(np.arange(len(ATTACKS)))
    ax.set_xticklabels([PRETTY[a] for a in ATTACKS], fontsize=9, color=week1.TEXT_PRIMARY)
    ax.set_ylabel("Final macro-F1", color=week1.TEXT_SECONDARY, fontsize=9)
    ax.set_ylim(0, max(0.8, table["final_macro_f1"].max() * 1.15))
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_title("RQ2: final macro-F1 by method and attack (mean of seeds)", loc="left",
                 fontsize=10, color=week1.TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=week1.SURFACE)
    plt.close(fig)


def chart_reputation(runs, out_path):
    """Reputation over rounds under the on-off attack, honest vs malicious nodes."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    fig.patch.set_facecolor(week1.SURFACE)
    for ax, method in zip(axes, ["reputation", "rep_slack"]):
        week1.style_axes(ax)
        seed_runs = [runs.get((method, "on_off", s)) for s in SEEDS]
        seed_runs = [r for r in seed_runs if r is not None]
        if not seed_runs:
            continue
        for round_number in week1.attack_rounds(seed_runs[0]["config"]):
            ax.axvspan(round_number - 0.5, round_number + 0.5, color="#efeeea", linewidth=0)
        tables = [reputation_by_round(r) for r in seed_runs]
        labels = []
        for column, name, color in [(0, "Honest nodes", "#2a78d6"), (1, "Attackers", "#eb6834")]:
            curves = [t[column] for t in tables if column in t]
            if not curves:
                continue
            mean = pd.concat(curves, axis=1).mean(axis=1)
            ax.plot(mean.index, mean.values, color=color, linewidth=2, label=name)
            labels.append((mean.values[-1], name))
        week1.add_end_labels(ax, labels, x=max(t.index.max() for t in tables))
        threshold = seed_runs[0]["config"].get("reputation", {}).get("threshold", 0.3)
        ax.axhline(threshold, color=week1.TEXT_SECONDARY, linewidth=1, linestyle=(0, (3, 2)))
        ax.set_title(f"{PRETTY[method]}: on-off attack", loc="left", fontsize=10, color=week1.TEXT_PRIMARY)
        ax.set_xlabel("Round", fontsize=9, color=week1.TEXT_SECONDARY)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Mean reputation of nodes that trained", fontsize=9, color=week1.TEXT_SECONDARY)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Reputation over rounds (grey = attack windows, dashed = selection threshold)",
                 x=0.01, ha="left", fontsize=10, color=week1.TEXT_PRIMARY)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=week1.SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default=None, help="default: <results>/week2_summary")
    args = parser.parse_args()
    out_dir = args.out or os.path.join(args.results, "week2_summary")
    os.makedirs(out_dir, exist_ok=True)

    runs = {}
    for method in METHODS + EXTRA_METHODS + ["edf_random", "edf_rep_slack"]:
        for attack in ATTACKS:
            for seed in SEEDS:
                run = load_run(args.results, f"week2_{method}_{attack}", seed)
                if run is not None:
                    runs[(method, attack, seed)] = run
    if not runs:
        sys.exit(f"No finished week2_* runs found in {args.results}")

    rows = []
    for (method, attack, seed), run in runs.items():
        with_fl, without_fl = deadline_miss_rates(run)
        honest_rep, malicious_rep = final_reputations(run)
        row = {
            "method": method, "attack": attack, "seed": seed,
            "final_macro_f1": week1.final_value(run, "test_macro_f1"),
            "collapsed": week1.final_value(run, "test_macro_f1") < week1.COLLAPSE_THRESHOLD,
            "miss_rate": with_fl, "miss_rate_without_fl": without_fl,
            "fl_caused_misses": with_fl - without_fl,
            "busy_share_selected": busy_share_of_selected(run),
            "late_updates_per_round": late_updates_per_round(run),
            "attacker_slot_share": attacker_selection_share(run),
            "honest_reputation": honest_rep, "malicious_reputation": malicious_rep,
        }
        if attack != "none":
            row["attacker_influence"] = float(week1.attacker_share_per_round(run, "influence").mean())
        if attack == "on_off" and (method, "none", seed) in runs:
            row["on_off_gap_windows"] = week1.on_off_gap(run, runs[(method, "none", seed)], in_window=True)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out_dir, "runs.csv"), index=False)

    def cell(method, attack, column, kind="number"):
        if column not in table.columns:              # e.g. no on-off run finished yet
            return "–"
        values = table[(table["method"] == method) & (table["attack"] == attack)][column].dropna()
        if values.empty:
            return "–"
        mean = values.mean()
        text = f"{mean:.2%}" if kind == "percent" else f"{mean:.3f}"
        if len(values) > 1:                       # a spread needs at least 2 seeds
            sd = values.std(ddof=1)
            text += f" ± {sd:.2%}" if kind == "percent" else f" ± {sd:.3f}"
        return text + ("" if len(values) == len(SEEDS) else f" (n={len(values)})")

    methods_present = [m for m in METHODS + EXTRA_METHODS if (table["method"] == m).any()]
    sections = ["# Week 2 results: workload-aware and reputation-based selection\n",
                "Edge-IIoTset, α = 0.5, 20 nodes (10 per round), 100 rounds, 20% malicious, workload on "
                f"(training policy: {runs[next(iter(runs))]['config']['workload']['training_policy']}). "
                "Final = mean of the last 10 rounds; ± = sd over seeds; (n=…) = fewer seeds finished.\n"]

    # RQ1 table
    body = []
    for method in methods_present:
        body.append([PRETTY[method], cell(method, "none", "miss_rate", "percent"),
                     cell(method, "none", "miss_rate_without_fl", "percent"),
                     cell(method, "none", "fl_caused_misses", "percent"),
                     cell(method, "none", "busy_share_selected", "percent"),
                     cell(method, "none", "final_macro_f1")])
    sections.append("## 1. RQ1: deadline misses with no attack\n\n" + week1.markdown_table(
        ["Method", "Miss rate", "Same jobs without FL", "Caused by FL", "Busy share of selected nodes",
         "Final macro-F1"], body)
        + "\n\nAbout 29% of node-rounds are busy, so random selection gives busy nodes about 29% of the slots.\n")

    def method_by_attack(column, title, kind="number"):
        header = ["Method"] + [PRETTY[a] for a in ATTACKS]
        body = [[PRETTY[m]] + [cell(m, a, column, kind) for a in ATTACKS] for m in methods_present]
        return f"## {title}\n\n" + week1.markdown_table(header, body) + "\n"

    sections.append(method_by_attack("final_macro_f1", "2. RQ2: final macro-F1"))
    collapsed = table[table["collapsed"]]
    if not collapsed.empty:
        sections.append("Collapsed runs (final macro-F1 < 0.1): " + ", ".join(
            f"{PRETTY[r.method]} / {PRETTY[r.attack]} / seed {r.seed}" for r in collapsed.itertuples()) + "\n")
    sections.append(method_by_attack("attacker_slot_share", "3. Share of training slots given to "
                                     "attackers (20% = random)", "percent"))
    sections.append(method_by_attack("attacker_influence", "4. Attackers' share of the new model "
                                     "(per attack round)", "percent"))
    sections.append(method_by_attack("miss_rate", "5. Deadline-miss rate under each attack", "percent"))

    body = []
    for method in ["reputation", "rep_slack"]:
        if (table["method"] == method).any():
            body.append([PRETTY[method]] + [
                f"{cell(method, a, 'honest_reputation')} / {cell(method, a, 'malicious_reputation')}"
                for a in ATTACKS[1:]])
    if body:
        sections.append("## 6. Final reputation: honest / attackers\n\n" + week1.markdown_table(
            ["Method"] + [PRETTY[a] for a in ATTACKS[1:]], body) + "\n")

    body = [[PRETTY[m], cell(m, "on_off", "on_off_gap_windows")] for m in methods_present]
    sections.append("## 7. On-off: macro-F1 drop during attack windows vs the same method's clean run\n\n"
                    + week1.markdown_table(["Method", "Drop during windows"], body) + "\n")

    edf_rows = []
    for name, label in [("edf_random", "Random"), ("edf_rep_slack", "Reputation + slack")]:
        if (table["method"] == name).any():
            edf_rows.append([label, cell(name, "none", "fl_caused_misses", "percent"),
                             cell(name, "none", "late_updates_per_round"),
                             cell(name, "none", "final_macro_f1")])
    if edf_rows:
        sections.append("## 8. EDF training policy (no attack)\n\n" + week1.markdown_table(
            ["Method", "Misses caused by FL", "Late updates per round", "Final macro-F1"], edf_rows) + "\n")

    summary = "\n".join(sections)
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write(summary)
    print(summary)

    chart_deadline_misses(table, os.path.join(out_dir, "deadline_misses.png"))
    chart_macro_f1(table, os.path.join(out_dir, "macro_f1.png"))
    chart_reputation(runs, os.path.join(out_dir, "reputation_on_off.png"))
    print(f"Saved tables, runs.csv and charts to {out_dir}/")


if __name__ == "__main__":
    main()
