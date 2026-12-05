"""Tests for reputation scoring, the reputation selectors and reputation-weighted aggregation."""

import numpy as np
import torch

from bcfl.aggregation import NodeUpdate, reputation_weighted
from bcfl.scoring import REPUTATION_DEFAULTS, reputation_scoring, round_scores
from bcfl.selection import reputation_selection, reputation_slack_selection

GLOBAL = {"layer": torch.zeros(4)}


def update(node_id, change, num_examples=100):
    """A node whose model is the global model plus `change`."""
    return NodeUpdate(node_id=node_id, partition_id=node_id,
                      weights={"layer": torch.tensor(change, dtype=torch.float32)},
                      num_examples=num_examples, train_loss=0.0)


def honest_crowd():
    # Five honest nodes all moving roughly the same way.
    return [update(1, [1.0, 1.0, 0.0, 0.0]), update(2, [1.1, 0.9, 0.1, 0.0]),
            update(3, [0.9, 1.1, 0.0, 0.1]), update(4, [1.0, 1.0, 0.1, 0.1]),
            update(5, [1.2, 0.8, 0.0, 0.0])]


def test_reversed_update_scores_zero_and_typical_update_scores_one():
    updates = honest_crowd() + [update(9, [-1.0, -1.0, 0.0, 0.0])]
    scores, _ = round_scores(updates, GLOBAL, min_effort=0.25)
    assert scores[9] == 0.0
    assert scores[1] > 0.95


def test_free_rider_scores_zero():
    updates = honest_crowd() + [update(9, [0.0, 0.0, 0.0, 0.0])]
    scores, _ = round_scores(updates, GLOBAL, min_effort=0.25)
    assert scores[9] == 0.0


def test_unusual_but_honest_update_is_neutral_not_punished():
    # Points in a different direction (other data), not the opposite one.
    updates = honest_crowd() + [update(9, [0.0, 0.0, 1.0, 1.0])]
    scores, _ = round_scores(updates, GLOBAL, min_effort=0.25)
    assert 0.4 < scores[9] < 0.75


def test_trust_falls_fast_and_rises_slowly():
    state = {"settings": dict(REPUTATION_DEFAULTS), "reputation": {}, "global_weights": GLOBAL}
    updates = honest_crowd() + [update(9, [-1.0, -1.0, 0.0, 0.0])]
    reputation = reputation_scoring(updates, state)
    # Attacker: 0.5 + 0.5 x (0 - 0.5) = 0.25. Honest (score ~1): 0.5 + 0.1 x (1 - 0.5) = 0.55.
    assert abs(reputation[9] - 0.25) < 1e-6
    assert abs(reputation[1] - 0.55) < 0.01


def test_nodes_not_selected_drift_back_towards_neutral():
    state = {"settings": dict(REPUTATION_DEFAULTS), "reputation": {7: 0.1}, "global_weights": GLOBAL}
    reputation = reputation_scoring(honest_crowd(), state)
    # 0.1 + 0.02 x (0.5 - 0.1) = 0.108
    assert abs(reputation[7] - 0.108) < 1e-9


def test_reputation_weighted_aggregation_shares():
    # Same data, reputations 0.9 and 0.1 -> influence 0.9 and 0.1 (CONCEPTS.md example).
    updates = [update(1, [1.0, 1.0, 1.0, 1.0]), update(2, [0.0, 0.0, 0.0, 0.0])]
    new_weights, influence = reputation_weighted(updates, scores={1: 0.9, 2: 0.1})
    assert abs(influence[1] - 0.9) < 1e-9 and abs(influence[2] - 0.1) < 1e-9
    assert torch.allclose(new_weights["layer"], torch.full((4,), 0.9))


def context_with(reputation, slack=None):
    settings = dict(REPUTATION_DEFAULTS)
    return {"scoring_state": {"settings": settings, "reputation": reputation}, "slack": slack or {}}


def test_reputation_selection_skips_distrusted_nodes():
    reputation = {1: 0.9, 2: 0.1, 3: 0.6, 4: 0.2, 5: 0.7}
    for seed in range(20):
        chosen = reputation_selection(list(reputation), 3, np.random.default_rng(seed), context_with(reputation))
        assert sorted(chosen) == [1, 3, 5]


def test_reputation_slack_selection_needs_trust_and_spare_cpu():
    reputation = {1: 0.9, 2: 0.1, 3: 0.6, 4: 0.8, 5: 0.7}
    slack = {1: 20.0, 2: 50.0, 3: 5.0, 4: -4.0, 5: 12.0}
    # Node 2 is idle but distrusted; node 4 is trusted but busy.
    for seed in range(20):
        chosen = reputation_slack_selection(list(reputation), 3, np.random.default_rng(seed),
                                            context_with(reputation, slack))
        assert sorted(chosen) == [1, 3, 5]


def test_reputation_slack_selection_falls_back_to_trusted_busy_nodes():
    reputation = {1: 0.9, 2: 0.1, 3: 0.6, 4: 0.8}
    slack = {1: 20.0, 2: 50.0, 3: -9.0, 4: -4.0}
    chosen = reputation_slack_selection(list(reputation), 3, np.random.default_rng(0),
                                        context_with(reputation, slack))
    assert chosen == [1, 4, 3]       # the trusted, free node; then trusted busy, most slack first
