"""Tests for the small helpers of scripts/summarise_final.py."""

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import summarise_final as final  # noqa: E402


def fake_runs():
    rows = []
    for seed in [0, 1, 2]:
        for attack, f1 in [("label_flip", 0.6), ("scaling", 0.2), ("free_rider", 0.7), ("on_off", 0.5)]:
            rows.append({"method": "rep_slack", "attack": attack, "seed": seed, "macro_f1": f1 + 0.01 * seed})
    return pd.DataFrame(rows)


def test_under_attack_averages_the_four_attacks_per_seed():
    per_seed = final.under_attack(fake_runs(), "rep_slack", "macro_f1")
    assert [round(v, 3) for v in per_seed] == [0.5, 0.51, 0.52]


def test_under_attack_skips_a_seed_with_a_missing_attack():
    runs = fake_runs()
    runs = runs[~((runs.seed == 2) & (runs.attack == "scaling"))]
    assert len(final.under_attack(runs, "rep_slack", "macro_f1")) == 2


def test_cell_formats_mean_and_sd():
    assert final.cell([0.5, 0.51, 0.52]) == "0.510 ± 0.010"
    assert final.cell([0.1065, 0.0965], digits=2, percent=True) == "10.15% ± 0.71"
    assert final.cell([]) == "–"
