# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile the final family and pass-rate distributions from sealed P1 receipts."""

import argparse
from collections import Counter, defaultdict

from p1_readjudicate import read, write
from rigging.filesystem.storage_path import StoragePath


def rate(difficulty):
    return f"{difficulty['counterpart_pass_rate']:.6g}" if difficulty else "UNMEASURED"


def band(difficulty):
    return difficulty["band"] if difficulty else "UNMEASURED"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=StoragePath)
    parser.add_argument("replay", type=StoragePath, nargs="+")
    args = parser.parse_args()
    baseline = read(args.runs / "p1-report.json")["families"]
    outcomes = {}
    rates = {}
    bands = defaultdict(lambda: defaultdict(Counter))
    for family, counts in baseline.items():
        outcomes[family] = Counter(
            {key.split(":")[1]: value for key, value in counts.items() if key.startswith("terminal:")}
        )
        rates[family] = Counter(
            {key.split(":")[1]: value for key, value in counts.items() if key.startswith("pass_rate:")}
        )
        rates[family]["UNMEASURED"] = counts.get("difficulty:UNMEASURED", 0)
        for key, value in counts.items():
            fields = key.split(":")
            if len(fields) == 3 and fields[0] == "difficulty":
                _, outcome, label = fields
                bands[family][outcome][label] = value
    seen = set()
    for receipt in args.replay:
        for task in read(receipt)["tasks"]:
            if task["proposal"] in seen:
                raise ValueError(f"Repeated proposal in replay receipts: {task['proposal']}")
            seen.add(task["proposal"])
            old = read(StoragePath(task["original_workpiece"]).parent / "status.json")
            if old["terminal"] != task["original_terminal"]:
                raise ValueError("Replay does not match the original status")
            family, old_terminal, new_terminal = task["family"], old["terminal"], task["terminal"]
            old_difficulty, new_difficulty = old["difficulty"], task["difficulty"]
            outcomes[family][old_terminal] -= 1
            outcomes[family][new_terminal] += 1
            rates[family][rate(old_difficulty)] -= 1
            rates[family][rate(new_difficulty)] += 1
            bands[family][old_terminal][band(old_difficulty)] -= 1
            bands[family][new_terminal][band(new_difficulty)] += 1
    audit = read(args.runs / "human-audit/receipt.json")
    totals = sum(outcomes.values(), Counter())
    band_totals = sum((counts for family in bands.values() for counts in family.values()), Counter())
    if dict(totals) != audit["reconciled_outcomes"] or dict(band_totals) != audit["reconciled_difficulty"]:
        raise ValueError("Final outcome or difficulty totals differ from the audit")
    for family in outcomes:
        expected = baseline[family]["scheduled"]
        if outcomes[family].total() != expected or rates[family].total() != expected:
            raise ValueError(f"Outcome or pass-rate counts do not cover {family}")
        if any(
            count < 0 for table in (outcomes[family], rates[family], *bands[family].values()) for count in table.values()
        ):
            raise ValueError(f"Negative reconciliation counts for {family}")
    totals_rate = sum(rates.values(), Counter())
    accepted_bands = sum((family["accepted"] for family in bands.values()), Counter())
    write(
        args.runs / "pre-release/reconciled-metrics.json",
        {
            "outcomes_by_family": outcomes,
            "counterpart_pass_rates_by_family": rates,
            "difficulty_by_family_and_outcome": bands,
            "counterpart_pass_rates": totals_rate,
            "accepted_difficulty": accepted_bands,
        },
    )
    print("P1_RECONCILED_METRICS", dict(totals_rate), dict(accepted_bands), flush=True)


if __name__ == "__main__":
    main()
