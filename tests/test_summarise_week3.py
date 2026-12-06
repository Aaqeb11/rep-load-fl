"""Checks for scripts/summarise_week3.py (loaded from its file, as scripts/ is not a package)."""

import importlib.util
import os

import numpy as np

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "summarise_week3.py")
spec = importlib.util.spec_from_file_location("summarise_week3", SCRIPT)
summarise = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarise)

CLASSES = ["Backdoor", "DDoS", "Normal"]      # Normal = 2


def run_with(confusion):
    return {"confusions": {r: np.array(confusion, dtype=float) for r in range(1, 101)}}


def test_attack_success_rate_all_attacks_counts_every_attack_row_called_normal():
    # Rows = true class, columns = predicted. Attack rows: Backdoor 10 (4 called Normal),
    # DDoS 30 (6 called Normal) -> (4 + 6) / (10 + 30) = 0.25. Normal rows are ignored.
    confusion = [[6, 0, 4], [0, 24, 6], [1, 2, 97]]
    asr = summarise.attack_success_rate(run_with(confusion), CLASSES, "all_attacks", "Normal")
    assert abs(asr - 0.25) < 1e-9


def test_attack_success_rate_single_source_class():
    confusion = [[6, 0, 4], [0, 24, 6], [1, 2, 97]]
    asr = summarise.attack_success_rate(run_with(confusion), CLASSES, "Backdoor", "Normal")
    assert abs(asr - 0.4) < 1e-9


def test_summary_cell_marks_missing_seeds():
    assert summarise.summary_cell([0.5]) == "0.500 (n=1)"
    assert summarise.summary_cell([]) == "–"
