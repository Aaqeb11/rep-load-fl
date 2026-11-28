"""SELECT step: which fog nodes train this round?

Every selector has the same shape:

    selector(node_ids, num_to_pick, rng, context) -> list of chosen node ids

- node_ids:     all fog nodes that are online
- num_to_pick:  how many should train this round
- rng:          a numpy random generator (so runs are repeatable)
- context:      a dictionary with extra information:
                  "slack": {node_id: seconds} - expected idle CPU time this round
                           minus the time training would take (workload model on)
                  "scoring_state": the scorer's memory: "reputation" {node_id: value}
                                   and "settings" (threshold, initial value, ...)

To add a new selector, write a function with this shape and add it to SELECTORS.
"""


def random_selection(node_ids, num_to_pick, rng, context):
    """Pick nodes at random, ignoring trust and load. This is the Step 1 baseline."""
    node_ids = sorted(node_ids)
    # Pick positions, not ids: Flower's node ids are huge numbers that numpy
    # would round off if we passed them in directly.
    positions = rng.choice(len(node_ids), size=num_to_pick, replace=False)
    return [node_ids[position] for position in positions]


def slack_selection(node_ids, num_to_pick, rng, context):
    """Load-aware baseline: only pick nodes that can afford training right now.

    A node "fits" if its slack is at least 0 (training is expected to fit in its
    idle CPU time this round). Pick at random among the nodes that fit, so the
    same few idle nodes are not chosen every round. If fewer than num_to_pick
    fit, take all of them and fill up with the nodes that have the most slack.
    Ignores trust: this is the "load only" baseline (like ELSA-FL).
    """
    slack = context["slack"]
    fits = sorted(node for node in node_ids if slack[node] >= 0)
    if len(fits) >= num_to_pick:
        positions = rng.choice(len(fits), size=num_to_pick, replace=False)
        return [fits[position] for position in positions]

    does_not_fit = [node for node in node_ids if slack[node] < 0]
    does_not_fit.sort(key=lambda node: slack[node], reverse=True)     # most slack first
    return fits + does_not_fit[:num_to_pick - len(fits)]


def pick_by_reputation(candidates, num_to_pick, rng, reputation):
    """Pick num_to_pick of the candidates at random, more trusted nodes more likely
    (chance proportional to reputation). Returns them in the order picked."""
    candidates = sorted(candidates)
    weights = [max(reputation[node], 1e-6) for node in candidates]
    total = sum(weights)
    chances = [w / total for w in weights]
    positions = rng.choice(len(candidates), size=num_to_pick, replace=False, p=chances)
    return [candidates[position] for position in positions]


def reputations_for(node_ids, context):
    """Every node's reputation; nodes never seen yet get the initial value."""
    state = context["scoring_state"]
    known = state.get("reputation", {})
    initial = state["settings"]["initial"]
    return {node: known.get(node, initial) for node in node_ids}


def reputation_selection(node_ids, num_to_pick, rng, context):
    """Trust-only baseline: skip distrusted nodes, prefer trusted ones. Ignores load.

    Nodes with reputation below the threshold are left out; among the rest, the
    chance of being picked is proportional to reputation. If too few nodes are
    above the threshold, fill up with the most trusted of the others.
    """
    reputation = reputations_for(node_ids, context)
    threshold = context["scoring_state"]["settings"]["threshold"]
    trusted = [node for node in node_ids if reputation[node] >= threshold]
    if len(trusted) >= num_to_pick:
        return pick_by_reputation(trusted, num_to_pick, rng, reputation)

    others = sorted((n for n in node_ids if reputation[n] < threshold), key=lambda n: reputation[n], reverse=True)
    return trusted + others[:num_to_pick - len(trusted)]


def reputation_slack_selection(node_ids, num_to_pick, rng, context):
    """THIS THESIS: pick nodes that are both trusted AND can afford training now.

    1. Candidates: reputation >= threshold AND slack >= 0 (training fits).
       Pick among them with chance proportional to reputation.
    2. If too few: add trusted nodes that don't fit, most slack first
       (they will hurt their real-time jobs least).
    3. If still too few: add the remaining nodes, most trusted first.
    """
    reputation = reputations_for(node_ids, context)
    slack = context["slack"]
    threshold = context["scoring_state"]["settings"]["threshold"]

    trusted_and_free = [n for n in node_ids if reputation[n] >= threshold and slack[n] >= 0]
    if len(trusted_and_free) >= num_to_pick:
        return pick_by_reputation(trusted_and_free, num_to_pick, rng, reputation)

    chosen = list(trusted_and_free)
    trusted_but_busy = [n for n in node_ids if reputation[n] >= threshold and slack[n] < 0]
    trusted_but_busy.sort(key=lambda n: slack[n], reverse=True)
    chosen += trusted_but_busy[:num_to_pick - len(chosen)]

    distrusted = sorted((n for n in node_ids if reputation[n] < threshold), key=lambda n: reputation[n], reverse=True)
    chosen += distrusted[:num_to_pick - len(chosen)]
    return chosen


SELECTORS = {
    "random": random_selection,
    "slack": slack_selection,
    "reputation": reputation_selection,
    "reputation_slack": reputation_slack_selection,
}


def get_selector(name):
    if name not in SELECTORS:
        raise ValueError(f"Unknown selection method '{name}'. Options: {list(SELECTORS)}")
    return SELECTORS[name]
