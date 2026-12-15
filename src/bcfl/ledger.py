"""A minimal simulated ledger: a hash chain of the reputation values.

Every round the coordinator adds one BLOCK to the chain:

    round           the round number
    reputations     the reputation of every fog node after this round's scoring
    model_hash      SHA-256 of the new global model's weights
    previous_hash   the hash of the block before (all zeros for the first block)
    hash            SHA-256 of all the fields above

Because each block contains the previous block's hash, changing any old value
breaks the chain from that block on: verify_chain() finds the first broken block.
So the record is tamper-EVIDENT. It is not tamper-PROOF: whoever keeps the only
copy could rewrite every hash after the change. Stopping that needs several parties
holding copies and checking each other (parent fog nodes, Hyperledger Fabric),
which is future work.

For the overhead measurement, the same reputations are also written to a PLAIN
log with no hashes (what a central database would store), and the time and bytes
of both are recorded every round:

    ledger.jsonl            the chain, one block per line
    reputations_plain.jsonl the same reputations, no hashes
    ledger_timing.csv       per round: seconds and bytes for plain vs chain
"""

import csv
import hashlib
import json
import os
import time

GENESIS_HASH = "0" * 64     # the "previous hash" of the very first block


def hash_text(text):
    """SHA-256 of a piece of text, as 64 hex characters."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_block_fields(fields):
    """Hash a block's fields (everything except its own hash).

    sort_keys=True writes the keys in a fixed order, so the same block always
    gives the same text, and so the same hash, when it is checked later.
    """
    return hash_text(json.dumps(fields, sort_keys=True))


def hash_model(weights):
    """SHA-256 of a model's weights (a PyTorch state dict), layer by layer in name order."""
    digest = hashlib.sha256()
    for layer_name in sorted(weights):
        digest.update(layer_name.encode("utf-8"))
        digest.update(weights[layer_name].detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def make_block(round_number, reputations, model_hash, previous_hash):
    """Build one block. `reputations` is {partition id: reputation}."""
    fields = {
        "round": int(round_number),
        # JSON keys must be text; "3" instead of 3.
        "reputations": {str(partition): float(value) for partition, value in reputations.items()},
        "model_hash": model_hash,
        "previous_hash": previous_hash,
    }
    block = dict(fields)
    block["hash"] = hash_block_fields(fields)
    return block


def verify_chain(blocks):
    """Check every block. Returns None if the chain is intact, otherwise the round
    number of the first block that does not match.

    A block is broken if its stored hash does not match its fields (someone changed
    a value), or its previous_hash does not match the block before it (someone
    rewrote or removed an earlier block).
    """
    expected_previous = GENESIS_HASH
    for block in blocks:
        fields = {key: value for key, value in block.items() if key != "hash"}
        if block["previous_hash"] != expected_previous:
            return block["round"]
        if hash_block_fields(fields) != block["hash"]:
            return block["round"]
        expected_previous = block["hash"]
    return None


def read_chain(path):
    """Read ledger.jsonl back into a list of blocks."""
    blocks = []
    with open(path) as f:
        for line in f:
            if line.strip():
                blocks.append(json.loads(line))
    return blocks


TIMING_COLUMNS = ["round", "plain_seconds", "chain_seconds", "model_hash_seconds",
                  "plain_bytes", "chain_bytes"]


class LedgerWriter:
    """Adds one block per round, and logs the overhead against a plain log."""

    def __init__(self, output_dir):
        self.chain_path = os.path.join(output_dir, "ledger.jsonl")
        self.plain_path = os.path.join(output_dir, "reputations_plain.jsonl")
        self.timing_path = os.path.join(output_dir, "ledger_timing.csv")
        open(self.chain_path, "w").close()          # start with empty files
        open(self.plain_path, "w").close()
        with open(self.timing_path, "w", newline="") as f:
            csv.writer(f).writerow(TIMING_COLUMNS)
        self.previous_hash = GENESIS_HASH

    def append(self, round_number, reputations, weights):
        """Record this round's reputations both ways, timing each."""
        # 1. Plain log: just the values, as a central database would store them.
        started = time.perf_counter()
        plain_line = json.dumps({
            "round": int(round_number),
            "reputations": {str(p): float(v) for p, v in reputations.items()},
        }, sort_keys=True) + "\n"
        with open(self.plain_path, "a") as f:
            f.write(plain_line)
        plain_seconds = time.perf_counter() - started

        # 2. Chain: hash the model, build the linked block, write it.
        started = time.perf_counter()
        model_hash = hash_model(weights)
        model_hash_seconds = time.perf_counter() - started
        block = make_block(round_number, reputations, model_hash, self.previous_hash)
        chain_line = json.dumps(block, sort_keys=True) + "\n"
        with open(self.chain_path, "a") as f:
            f.write(chain_line)
        chain_seconds = time.perf_counter() - started
        self.previous_hash = block["hash"]

        with open(self.timing_path, "a", newline="") as f:
            csv.writer(f).writerow([
                round_number, plain_seconds, chain_seconds, model_hash_seconds,
                len(plain_line.encode("utf-8")), len(chain_line.encode("utf-8")),
            ])
        return block
