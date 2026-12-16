"""Final results of the thesis: every table and chart for the Results chapter, in one place.

Reads, from one results folder:
    week3_<method>_<attack>_alpha0.5_seed<s>/   the Week 3 grid plus the final-week runs
    ledger_rep_slack_none_alpha0.5_seed<s>/      the simulated-ledger runs
    centralised/seed<s>.csv                      the centralised upper bound

and writes to <out> (default results/final):
    results.md                    all tables (mean ± sd over seeds)
    runs.csv                      one row per run: every number used in the tables
    f1_no_attack_vs_attack.png    macro-F1 per method, with the centralised ceiling
    label_flip_asr.png            attacks waved through as Normal, per 100
    deadline_misses.png           real-time deadline misses per 1,000 jobs, anyway vs caused by FL
    cap_by_seed.png               the scaling attack over 5 seeds, with and without the weight cap

Conventions (the same as the Week 1-3 summaries):
- a run's macro-F1 / accuracy / attack success rate = average over its last 10 rounds
- "under attack" = for each seed, the average over the 4 attacks; then mean ± sd over seeds
- deadline misses come from the no-attack runs; "caused by FL" = with training minus
  the same jobs without training (the digital twin)
- the centralised ceiling = average of its last 5 epochs (to match the FL averaging)

Usage:
    python scripts/summarise_final.py --results results --meta data/edgeiiot/meta.json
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
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarise_ledger as ledger_summary  # noqa: E402
import summarise_week1 as week1  # noqa: E402
import summarise_week2 as week2  # noqa: E402
import summarise_week3 as week3  # noqa: E402

MAIN_METHODS = ["random", "random_krum", "random_trimmed", "slack", "slack_trimmed", "reputation", "rep_slack"]
ABLATION_METHODS = ["random", "random_repweight", "rep_slack_fedavg", "rep_slack"]
ALL_METHODS = MAIN_METHODS + ["rep_slack_fedavg", "random_repweight", "rep_slack_cap"]
ATTACKS = ["label_flip", "scaling", "free_rider", "on_off"]
MAIN_SEEDS = [0, 1, 2]
CAP_SEEDS = [0, 1, 2, 3, 4]
PROPOSED = "rep_slack"
CEILING_EPOCHS = 5
COLLAPSED_BELOW = 0.5        # a scaling run ending below this macro-F1 counts as collapsed

PRETTY = dict(week3.PRETTY)
PRETTY.update({"slack_trimmed": "Load-only + trimmed mean", "rep_slack_cap": "Proposed + weight cap"})

BLUE, ORANGE, GRAY, INK, GRID = "#257de0", "#f47230", "#b4b2a9", "#444444", "#e7e7e7"
PURPLE = "#7f77dd"      # the capped variant of the proposed method


# ----------------------------------------------------------------------------
# One row per run
# ----------------------------------------------------------------------------
def measure_run(run, class_names, method, attack, seed):
    """Every number the tables need from one run."""
    with_fl, without_fl = week2.deadline_miss_rates(run)
    row = {
        "method": method, "attack": attack, "seed": seed,
        "macro_f1": week1.final_value(run, "test_macro_f1"),
        "accuracy": week1.final_value(run, "test_accuracy"),
        "asr": week3.attack_success_rate(run, class_names, "all_attacks", "Normal"),
        "misses_per_1000": with_fl * 1000,
        "misses_anyway_per_1000": without_fl * 1000,
        "fl_misses_per_1000": (with_fl - without_fl) * 1000,
        "attacker_slots": week2.attacker_selection_share(run),
        "attacker_influence": np.nan,
    }
    if attack != "none":
        row["attacker_influence"] = float(week1.attacker_share_per_round(run, "influence").mean())
    return row


def collect_runs(results_dir, class_names):
    rows = []
    for method in ALL_METHODS:
        for attack in ["none"] + ATTACKS:
            for seed in CAP_SEEDS:
                run = week3.load_run(results_dir, f"week3_{method}_{attack}", seed)
                if run is not None:
                    rows.append(measure_run(run, class_names, method, attack, seed))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def values(runs, method, attack, column, seeds=MAIN_SEEDS):
    """The column's value for each seed (in seed order), skipping missing runs."""
    chosen = runs[(runs.method == method) & (runs.attack == attack) & (runs.seed.isin(seeds))]
    return chosen.sort_values("seed")[column].tolist()


def under_attack(runs, method, column, seeds=MAIN_SEEDS):
    """For each seed, the average over the 4 attacks (only seeds with all 4 attacks)."""
    per_seed = []
    for seed in seeds:
        per_attack = [values(runs, method, attack, column, [seed]) for attack in ATTACKS]
        if all(len(v) == 1 for v in per_attack):
            per_seed.append(float(np.mean([v[0] for v in per_attack])))
    return per_seed


def cell(numbers, digits=3, percent=False):
    """'mean ± sd' (sd over seeds), or '–' when there is nothing to show."""
    numbers = [n for n in numbers if not pd.isna(n)]
    if not numbers:
        return "–"
    mean = float(np.mean(numbers))
    sd = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else 0.0
    if percent:
        return f"{mean * 100:.{digits}f}% ± {sd * 100:.{digits}f}"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def centralised_ceiling(results_dir):
    """(last-epoch scores, last-5-epoch averages) per seed, from results/centralised/."""
    last, averaged = [], []
    for seed in MAIN_SEEDS:
        path = os.path.join(results_dir, "centralised", f"seed{seed}.csv")
        if os.path.exists(path):
            history = pd.read_csv(path)
            last.append(history["test_macro_f1"].iloc[-1])
            averaged.append(history["test_macro_f1"].iloc[-CEILING_EPOCHS:].mean())
    return last, averaged


# ----------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------
def table_main(runs):
    rows = []
    for method in MAIN_METHODS:
        per_attack_means = {a: np.mean(values(runs, method, a, "macro_f1")) for a in ATTACKS}
        worst = min(per_attack_means, key=per_attack_means.get)
        rows.append([
            PRETTY[method],
            cell(values(runs, method, "none", "macro_f1")),
            cell(under_attack(runs, method, "macro_f1")),
            f"{per_attack_means[worst]:.3f} ({PRETTY[worst]})",
            cell(values(runs, method, "label_flip", "asr"), digits=2, percent=True),
            cell(values(runs, method, "none", "fl_misses_per_1000"), digits=1),
        ])
    return week1.markdown_table(
        ["Method", "Macro-F1, no attack ↑", "Macro-F1 under attack ↑", "Worst attack (mean F1)",
         "Label flip: attacks called Normal ↓", "Extra deadline misses from FL, per 1,000 jobs ↓"],
        rows)


def table_per_attack(runs, column, digits=3):
    rows = []
    for method in MAIN_METHODS:
        rows.append([PRETTY[method]] + [cell(values(runs, method, a, column), digits) for a in ATTACKS])
    return week1.markdown_table(["Method"] + [PRETTY[a] for a in ATTACKS], rows)


def table_ablation(runs):
    rows = []
    for method in ABLATION_METHODS:
        rows.append([
            week3.ABLATION_LABELS[method],
            cell(values(runs, method, "none", "macro_f1")),
            cell(under_attack(runs, method, "macro_f1")),
            cell(values(runs, method, "label_flip", "asr"), digits=2, percent=True),
            cell(values(runs, method, "none", "fl_misses_per_1000"), digits=1),
        ])
    return week1.markdown_table(
        ["Selection / weighting", "Macro-F1, no attack", "Macro-F1 under attack",
         "Label flip: attacks called Normal", "Extra deadline misses from FL, per 1,000"], rows)


def table_cap(runs):
    rows = []
    for method in ["rep_slack", "rep_slack_cap"]:
        per_seed = values(runs, method, "scaling", "macro_f1", CAP_SEEDS)
        collapsed = sum(1 for f1 in per_seed if f1 < COLLAPSED_BELOW)
        rows.append([PRETTY[method]] + [f"{f1:.3f}" for f1 in per_seed]
                    + [cell(per_seed), f"{collapsed} of {len(per_seed)}",
                       cell(values(runs, method, "scaling", "attacker_influence", CAP_SEEDS), digits=3)])
    clean = [
        "",
        "",
        "No attack, same seeds 0-2: proposed "
        f"{cell(values(runs, 'rep_slack', 'none', 'macro_f1'))}, with the cap "
        f"{cell(values(runs, 'rep_slack_cap', 'none', 'macro_f1'))}.",
    ]
    return week1.markdown_table(
        ["Scaling attack (s = −1)"] + [f"Seed {s}" for s in CAP_SEEDS]
        + ["Mean ± sd", f"Runs below {COLLAPSED_BELOW}", "Attackers' share of the model"], rows) + "\n".join(clean)


def table_ceiling(runs, results_dir):
    last, averaged = centralised_ceiling(results_dir)
    if not averaged:
        return "No centralised runs found."
    ceiling = float(np.mean(averaged))
    lines = [
        f"Centralised model (same network, all training data, 20 epochs): macro-F1 "
        f"{cell(averaged)} averaged over the last {CEILING_EPOCHS} epochs "
        f"({cell(last)} at the last epoch alone).",
        "",
        "",
    ]
    rows = []
    for method in MAIN_METHODS:
        clean = values(runs, method, "none", "macro_f1")
        attacked = under_attack(runs, method, "macro_f1")
        rows.append([PRETTY[method], f"{np.mean(clean) / ceiling:.0%}", f"{np.mean(attacked) / ceiling:.0%}"])
    return "\n".join(lines) + week1.markdown_table(
        ["Method", "Share of the ceiling, no attack", "Share of the ceiling, under attack"], rows)


def table_ledger(results_dir):
    folders = sorted(f for f in os.listdir(results_dir) if f.startswith("ledger_"))
    folders = [os.path.join(results_dir, f) for f in folders
               if os.path.exists(os.path.join(results_dir, f, "ledger_timing.csv"))]
    if not folders:
        return "No ledger runs found."
    table = pd.DataFrame([ledger_summary.summarise_run(folder) for folder in folders])
    rows = [
        ["Time per round, ms", cell(table["plain ms/round"]), cell(table["chain ms/round"])],
        ["... of which hashing the model, ms", "–", cell(table["model hash ms/round"])],
        ["Share of an FL round's time", "–", f"{table['chain share of round time %'].mean():.3f}%"],
        ["Storage per round, bytes", cell(table["plain bytes/round"], 0), cell(table["chain bytes/round"], 0)],
        ["Storage for 100 rounds, KB", cell(table["plain KB total"], 1), cell(table["chain KB total"], 1)],
        ["Verify the whole chain, ms", "–", cell(table["verify ms (whole chain)"], 2)],
    ]
    extra = (table["chain bytes/round"].mean() / table["plain bytes/round"].mean() - 1) * 100
    note = (f"\n\n{len(table)} runs (proposed method, no attack). Chain intact in every run: "
            f"{bool(table['chain intact'].all())}. Tamper test: one reputation changed in block "
            f"{int(table['tamper at round'].iloc[0])}, detected at block(s) "
            f"{sorted(set(int(x) for x in table['detected at round']))}. The chain needs {extra:.0f}% "
            "more storage than the plain log.")
    return week1.markdown_table(["Measure", "Plain log", "Hash chain"], rows) + note


# ----------------------------------------------------------------------------
# Charts
# ----------------------------------------------------------------------------
def tidy(ax, xlabel):
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, color=INK)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.tick_params(axis="x", colors=INK)


def title_block(fig, title, subtitle):
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, color="#1a1a1a")
    fig.text(0.01, 0.915, subtitle, ha="left", va="top", fontsize=10.5, color="#666666")


def method_colours(methods):
    return [ORANGE if m == PROPOSED else BLUE for m in methods]


def chart_f1(runs, results_dir, out_path):
    clean = [np.mean(values(runs, m, "none", "macro_f1")) for m in MAIN_METHODS]
    attacked = [np.mean(under_attack(runs, m, "macro_f1")) for m in MAIN_METHODS]
    _, averaged = centralised_ceiling(results_dir)
    fig, ax = plt.subplots(figsize=(9, 5.6))
    fig.subplots_adjust(left=0.24, right=0.95, top=0.76, bottom=0.12)
    positions = np.arange(len(MAIN_METHODS))
    ax.barh(positions - 0.2, clean, height=0.38, color=GRAY)
    ax.barh(positions + 0.2, attacked, height=0.38, color=method_colours(MAIN_METHODS))
    for p, (a, b) in enumerate(zip(clean, attacked)):
        ax.text(a + 0.008, p - 0.2, f"{a:.2f}", va="center", fontsize=9.5, color=INK)
        ax.text(b + 0.008, p + 0.2, f"{b:.2f}", va="center", fontsize=9.5, color=INK)
    handles = [Patch(color=GRAY, label="No attack"), Patch(color=BLUE, label="Under attack (baselines)"),
               Patch(color=ORANGE, label="Under attack (proposed)")]
    if averaged:
        ceiling = float(np.mean(averaged))
        ax.axvline(ceiling, color="#1a1a1a", linestyle="--", linewidth=1.2)
        ax.text(ceiling + 0.008, -0.45, f"centralised\nceiling {ceiling:.2f}",
                ha="left", va="center", fontsize=9.5, color="#1a1a1a")
    ax.set_yticks(positions, [PRETTY[m] for m in MAIN_METHODS])
    ax.set_xlim(0, 0.9)
    tidy(ax, "Macro-F1 (higher is better)")
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9.5)
    title_block(fig, "Detector quality: the gap between the bars is the damage done by attackers",
                "Mean of 3 seeds. Under attack = average over label flip, scaling (s = -1), free-riding, on-off (s = -5).")
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def chart_asr(runs, out_path):
    asr = [np.mean(values(runs, m, "label_flip", "asr")) * 100 for m in MAIN_METHODS]
    fig, ax = plt.subplots(figsize=(9, 5))
    fig.subplots_adjust(left=0.24, right=0.95, top=0.8, bottom=0.13)
    ax.barh([PRETTY[m] for m in MAIN_METHODS], [max(v, 0.06) for v in asr],
            color=method_colours(MAIN_METHODS), height=0.6)
    for p, v in enumerate(asr):
        label = "about 0" if v < 0.005 else (f"{v:.2f}" if v < 1 else f"{v:.1f}")
        ax.text(max(v, 0.06) + 0.15, p, label, va="center", fontsize=10, color=INK)
    ax.set_xlim(0, max(asr) * 1.15 + 0.5)
    tidy(ax, 'Attack test records classified as "Normal", out of 100 (lower is better)')
    title_block(fig, "Label flip: how many real attacks slip through as Normal?",
                "Mean of 3 seeds. In the no-attack runs this is about 0 in 100 for every method.")
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def chart_deadlines(runs, out_path):
    anyway = [np.mean(values(runs, m, "none", "misses_anyway_per_1000")) for m in MAIN_METHODS]
    extra = [np.mean(values(runs, m, "none", "fl_misses_per_1000")) for m in MAIN_METHODS]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(left=0.24, right=0.95, top=0.76, bottom=0.13)
    names = [PRETTY[m] for m in MAIN_METHODS]
    ax.barh(names, anyway, color=GRAY, height=0.6)
    ax.barh(names, extra, left=anyway, color=method_colours(MAIN_METHODS), height=0.6)
    for p, (a, e) in enumerate(zip(anyway, extra)):
        ax.text(a + e + 0.6, p, f"+{e:.1f}", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, max(a + e for a, e in zip(anyway, extra)) * 1.15)
    tidy(ax, "Missed deadlines per 1,000 real-time jobs (no attack)")
    ax.legend(handles=[Patch(color=GRAY, label="Missed anyway (no training)"),
                       Patch(color=BLUE, label="Extra from FL (baselines)"),
                       Patch(color=ORANGE, label="Extra from FL (proposed)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=9)
    title_block(fig, "Real-time jobs: how many extra deadline misses does FL cause?",
                "Mean of 3 seeds. Each round is simulated with and without training on the same jobs;\n"
                "the coloured part is the difference.")
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def chart_cap(runs, out_path):
    without = values(runs, "rep_slack", "scaling", "macro_f1", CAP_SEEDS)
    capped = values(runs, "rep_slack_cap", "scaling", "macro_f1", CAP_SEEDS)
    if len(without) != len(CAP_SEEDS) or len(capped) != len(CAP_SEEDS):
        return
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.1, right=0.97, top=0.74, bottom=0.14)
    positions = np.arange(len(CAP_SEEDS))
    ax.bar(positions - 0.2, without, width=0.38, color=ORANGE, label="Proposed")
    ax.bar(positions + 0.2, capped, width=0.38, color=PURPLE, label="Proposed + weight cap")
    for p, (a, b) in enumerate(zip(without, capped)):
        ax.text(p - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=9, color=INK)
        ax.text(p + 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(positions, [f"Seed {s}" for s in CAP_SEEDS])
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Macro-F1 under the scaling attack", color=INK)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9.5)
    title_block(fig, "The weight cap delays the scaling-attack collapse but does not prevent it",
                "Scaling attack (s = -1), 5 seeds. A bar near 0 is a run whose model collapsed before the end.")
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--meta", default="data/edgeiiot/meta.json")
    parser.add_argument("--out", default=None, help="default: <results>/final")
    args = parser.parse_args()
    out_dir = args.out or os.path.join(args.results, "final")
    os.makedirs(out_dir, exist_ok=True)

    with open(args.meta) as f:
        class_names = json.load(f)["class_names"]
    runs = collect_runs(args.results, class_names)
    runs.to_csv(os.path.join(out_dir, "runs.csv"), index=False)

    sections = [
        "# Final results\n",
        f"{len(runs)} FL runs. Mean ± standard deviation over seeds 0-2 unless stated. "
        "A run's score is the average of its last 10 rounds.\n",
        "## 1. Main comparison\n", table_main(runs),
        "\n## 2. Macro-F1 per attack\n", table_per_attack(runs, "macro_f1"),
        "\n## 3. Attackers' share of the model per attack (influence; 0.20 = their share if treated like everyone)\n",
        table_per_attack(runs, "attacker_influence"),
        "\n## 4. Attackers' share of the training slots per attack (0.20 if chosen at random)\n",
        table_per_attack(runs, "attacker_slots"),
        "\n## 5. Ablation: selection and weighting switched on and off\n", table_ablation(runs),
        "\n## 6. Weight cap for the scaling attack (5 seeds)\n", table_cap(runs),
        "\n## 7. Centralised upper bound\n", table_ceiling(runs, args.results),
        "\n## 8. Simulated ledger: overhead and tamper test\n", table_ledger(args.results),
    ]
    text = "\n".join(sections) + "\n"
    with open(os.path.join(out_dir, "results.md"), "w") as f:
        f.write(text)

    chart_f1(runs, args.results, os.path.join(out_dir, "f1_no_attack_vs_attack.png"))
    chart_asr(runs, os.path.join(out_dir, "label_flip_asr.png"))
    chart_deadlines(runs, os.path.join(out_dir, "deadline_misses.png"))
    chart_cap(runs, os.path.join(out_dir, "cap_by_seed.png"))
    print(text)
    print(f"Saved tables, runs.csv and charts in {out_dir}")


if __name__ == "__main__":
    main()
