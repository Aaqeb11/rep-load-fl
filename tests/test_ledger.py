"""Tests for the simulated ledger (hash chain of reputations)."""

import torch

from bcfl.ledger import (
    GENESIS_HASH,
    LedgerWriter,
    hash_block_fields,
    hash_model,
    make_block,
    read_chain,
    verify_chain,
)


def build_chain(num_rounds):
    """A small chain: 3 nodes, reputations that change a little every round."""
    blocks = []
    previous = GENESIS_HASH
    for round_number in range(1, num_rounds + 1):
        reputations = {0: 0.5 + 0.01 * round_number, 1: 0.5, 2: 0.4}
        block = make_block(round_number, reputations, model_hash="m" * 64, previous_hash=previous)
        blocks.append(block)
        previous = block["hash"]
    return blocks


def test_an_untouched_chain_verifies():
    assert verify_chain(build_chain(10)) is None


def test_changing_one_old_reputation_is_detected_at_that_block():
    blocks = build_chain(10)
    blocks[3]["reputations"]["2"] = 0.9          # round 4: raise node 2's reputation
    assert verify_chain(blocks) == 4


def test_recomputing_the_changed_block_still_breaks_the_next_one():
    # A smarter tamperer also fixes the changed block's own hash...
    blocks = build_chain(10)
    blocks[3]["reputations"]["2"] = 0.9
    fields = {key: value for key, value in blocks[3].items() if key != "hash"}
    blocks[3]["hash"] = hash_block_fields(fields)
    # ...but block 5 still points at the OLD hash of block 4.
    assert verify_chain(blocks) == 5


def test_removing_a_block_is_detected():
    blocks = build_chain(10)
    del blocks[5]                                 # drop round 6
    assert verify_chain(blocks) == 7


def test_model_hash_changes_when_one_weight_changes():
    weights = {"layer.weight": torch.zeros(3, 2), "layer.bias": torch.zeros(3)}
    before = hash_model(weights)
    weights["layer.bias"][1] = 1e-6
    assert hash_model(weights) != before


def test_writer_files_read_back_and_verify(tmp_path):
    writer = LedgerWriter(str(tmp_path))
    weights = {"layer.weight": torch.ones(2, 2)}
    for round_number in range(1, 6):
        writer.append(round_number, {0: 0.5, 1: 0.3 + 0.01 * round_number}, weights)

    blocks = read_chain(str(tmp_path / "ledger.jsonl"))
    assert len(blocks) == 5
    assert verify_chain(blocks) is None

    timing_lines = (tmp_path / "ledger_timing.csv").read_text().strip().splitlines()
    assert len(timing_lines) == 6                 # header + 5 rounds
    plain_lines = (tmp_path / "reputations_plain.jsonl").read_text().strip().splitlines()
    assert len(plain_lines) == 5
