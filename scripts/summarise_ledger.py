"""Summarise the simulated-ledger runs: time and storage overhead, and a tamper test.

Reads every results/ledger_*/ folder (made with ledger.enabled=true) and reports,
averaged over the runs (seeds):
- time per round to write the plain log vs the hash chain (and how much of that is
  hashing the model), and the chain's time as a share of a whole FL round
- bytes per round and in total for the plain log vs the chain
- time to verify the whole chain
- a tamper test: change one reputation in an old block and check that
  verification points at exactly that block

Usage:
    python scripts/summarise_ledger.py --results results
"""

import argparse
import copy
import glob
import os
import time

import numpy as np
import pandas as pd

from bcfl.ledger import read_chain, verify_chain

TAMPER_ROUND = 40          # which block the tamper test changes


def summarise_run(folder):
    timing = pd.read_csv(os.path.join(folder, "ledger_timing.csv"))
    rounds = pd.read_csv(os.path.join(folder, "rounds.csv"))
    blocks = read_chain(os.path.join(folder, "ledger.jsonl"))

    started = time.perf_counter()
    intact = verify_chain(blocks) is None
    verify_seconds = time.perf_counter() - started

    # Tamper test on a copy: raise one node's reputation in an old block.
    tamper_round = min(TAMPER_ROUND, len(blocks))      # short test runs have fewer blocks
    tampered = copy.deepcopy(blocks)
    target = tampered[tamper_round - 1]
    first_node = sorted(target["reputations"])[0]
    target["reputations"][first_node] = 0.99
    detected_at = verify_chain(tampered)

    round_seconds = rounds["round_seconds"].iloc[1:].mean()      # skip round 0 (no training)
    return {
        "run": os.path.basename(folder),
        "blocks": len(blocks),
        "chain intact": intact,
        "plain ms/round": timing["plain_seconds"].mean() * 1000,
        "chain ms/round": timing["chain_seconds"].mean() * 1000,
        "model hash ms/round": timing["model_hash_seconds"].mean() * 1000,
        "chain share of round time %": timing["chain_seconds"].mean() / round_seconds * 100,
        "plain bytes/round": timing["plain_bytes"].mean(),
        "chain bytes/round": timing["chain_bytes"].mean(),
        "plain KB total": timing["plain_bytes"].sum() / 1024,
        "chain KB total": timing["chain_bytes"].sum() / 1024,
        "verify ms (whole chain)": verify_seconds * 1000,
        "tamper at round": tamper_round,
        "detected at round": detected_at,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    folders = sorted(glob.glob(os.path.join(args.results, "ledger_*")))
    folders = [f for f in folders if os.path.exists(os.path.join(f, "ledger_timing.csv"))]
    if not folders:
        raise SystemExit(f"No ledger_* runs with ledger files in {args.results}")

    table = pd.DataFrame([summarise_run(folder) for folder in folders])
    print(table.round(3).to_string(index=False))

    numeric = table.select_dtypes(include=[np.number]).drop(columns=["tamper at round", "blocks"])
    means = numeric.mean()
    sds = numeric.std() if len(table) > 1 else numeric.mean() * 0
    lines = [
        "# Simulated ledger: overhead and tamper test\n",
        f"{len(table)} run(s): {', '.join(table['run'])}. "
        f"Chain intact in all runs: {bool(table['chain intact'].all())}. "
        f"Tamper test (one reputation changed in block {sorted(set(table['tamper at round']))}) "
        f"detected at block(s): {sorted(set(table['detected at round']))}.\n",
        "| Measure | Mean | ± sd |",
        "|---|---|---|",
    ]
    for measure in numeric.columns:
        if measure == "detected at round":
            continue
        lines.append(f"| {measure} | {means[measure]:.3f} | {sds[measure]:.3f} |")
    lines.append(
        f"\nStorage overhead of the chain over the plain log: "
        f"{(means['chain bytes/round'] / means['plain bytes/round'] - 1) * 100:.0f}% more bytes."
    )
    out_path = os.path.join(args.results, "ledger_summary.md")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
