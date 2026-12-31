"""SCORE step: how much should we trust each node's update?

Every scorer has the same shape:

    scorer(updates, state) -> {node_id: score}

- updates: list of NodeUpdate objects from this round (see aggregation.py)
- state:   a dictionary the scorer can use to remember things between rounds
           (each node's reputation, the reputation settings, and the global
           model the nodes started from, put there by the strategy)

Scores are numbers where 1.0 means "fully trusted" and 0.0 means "ignore".

To add a new scorer, write a function with this shape and add it to SCORERS.
"""

import torch

# Reputation settings (config section "reputation"); all can be overridden.
REPUTATION_DEFAULTS = {
    "initial": 0.5,          # a new node starts neutral
    "rise_rate": 0.1,        # good behaviour moves reputation 10% of the way up ...
    "fall_rate": 0.5,        # ... bad behaviour moves it 50% of the way down (lose trust fast)
    "recovery_rate": 0.02,   # nodes not selected drift slowly back towards "initial"
    "threshold": 0.3,        # selectors skip nodes below this reputation
    "min_effort": 0.25,      # an update smaller than 25% of the typical one counts as "no work"
}


def get_reputation_settings(config):
    settings = dict(REPUTATION_DEFAULTS)
    settings.update(config.get("reputation", {}))
    return settings


def no_scoring(updates, state):
    """Trust every node equally. This is the Step 1 baseline."""
    return {update.node_id: 1.0 for update in updates}


# ----------------------------------------------------------------------------
# Reputation
# ----------------------------------------------------------------------------
def flatten_change(update, global_weights):
    """The node's change this round (its model minus the model it received),
    as one long vector."""
    parts = []
    for name in sorted(global_weights):
        parts.append((update.weights[name].float() - global_weights[name].float()).flatten())
    return torch.cat(parts)


def round_scores(updates, global_weights, min_effort):
    """How good each update looks THIS round, between 0 and 1.

    direction: cosine similarity between the node's change and the median change
               of all nodes this round (the median is not pulled by a few
               attackers). Same direction = 1, opposite (reversed update) = -1.
               With non-IID data even honest nodes only reach about 0.4-0.6, so
               each node is compared with the TYPICAL node this round
               (ratio = direction / median direction) and mapped to 0-1:
                   alignment = (1 + ratio) / 2, kept between 0 and 1
               same way as the typical node -> 1; a different way (honest but
               unusual data) -> about 0.5, neutral; the opposite way (a reversed
               update) -> 0.
    effort:    size of the node's change compared with the median size. A node
               that barely changed the model (free-rider) has effort near 0.

    score = alignment x min(1, effort / min_effort)
    """
    changes = [flatten_change(u, global_weights) for u in updates]
    stacked = torch.stack(changes)
    median_change = stacked.median(dim=0).values
    sizes = stacked.norm(dim=1)
    typical_size = sizes.median()

    directions = []
    for change, size in zip(changes, sizes):
        if size == 0 or median_change.norm() == 0:
            directions.append(0.0)
        else:
            directions.append(float(torch.dot(change, median_change) / (size * median_change.norm())))
    typical_direction = float(torch.tensor(directions).median())

    scores = {}
    details = {}
    for update, direction, size in zip(updates, directions, sizes):
        if typical_direction > 0:
            ratio = direction / typical_direction
        else:
            ratio = direction                     # no clear typical direction this round
        alignment = min(1.0, max(0.0, (1 + ratio) / 2))
        effort = float(size / typical_size) if typical_size > 0 else 0.0
        score = alignment * min(1.0, effort / min_effort)
        scores[update.node_id] = score
        details[update.node_id] = {"direction": direction, "typical_direction": typical_direction, "alignment": alignment, "effort": effort}
    return scores, details


def reputation_scoring(updates, state):
    """Reputation with memory (the method of this thesis).

    Each round: score every update (round_scores), then move each node's
    reputation towards that score. Trust falls fast (fall_rate) and rises slowly
    (rise_rate), so an on-off attacker loses in a few bad rounds what took many
    good rounds to build. Nodes that did not train this round drift slowly back
    towards the initial value (recovery_rate), so a node judged unfairly early can
    get another chance.

    Returns {node_id: reputation} for EVERY node known so far; the aggregator uses
    the ones that trained, the selectors use all of them.
    """
    settings = state["settings"]
    reputation = state.setdefault("reputation", {})
    scores, details = round_scores(updates, state["global_weights"], settings["min_effort"])

    for node_id in list(reputation):
        if node_id not in scores:
            reputation[node_id] += settings["recovery_rate"] * (settings["initial"] - reputation[node_id])

    for node_id, score in scores.items():
        old = reputation.get(node_id, settings["initial"])
        rate = settings["rise_rate"] if score >= old else settings["fall_rate"]
        reputation[node_id] = old + rate * (score - old)

    state["last_round_scores"] = scores
    state["last_round_details"] = details
    return dict(reputation)


SCORERS = {
    "none": no_scoring,
    "reputation": reputation_scoring,
}


def get_scorer(name):
    if name not in SCORERS:
        raise ValueError(f"Unknown scoring method '{name}'. Options: {list(SCORERS)}")
    return SCORERS[name]
