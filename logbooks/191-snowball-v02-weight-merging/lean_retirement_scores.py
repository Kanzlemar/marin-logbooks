# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Classify sealed Lean checkpoint variants using unrounded paired score deltas."""

import json
from math import fsum

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.weight_merging.snowball_v02.followup_report import (
    EXPECTED,
    PROOFNET_FAMILY,
    candidate_score,
    proofnet_skips,
    run_index,
    sealed_runs,
)
from experiments.weight_merging.snowball_v02.lean_merge import RECIPES
from experiments.weight_merging.snowball_v02.merge import ROOT

VARIANTS = (
    *RECIPES,
    "lean-adaptive-100",
    "lean-adaptive-125",
    "lean-adaptive-08",
    "lean-serial-iso",
)
OUTPUT = f"{ROOT}/provenance/lean-retirement-classification.json"


def main() -> None:
    configure_coreweave_s3()
    skipped = proofnet_skips()
    runs = {variant: sealed_runs(run_index(variant)) for variant in ("control", *VARIANTS)}
    required = {variant: set(EXPECTED) - ({PROOFNET_FAMILY} if variant in skipped else set()) for variant in runs}
    missing = {variant: sorted(required[variant] - index.keys()) for variant, index in runs.items()}
    if any(missing.values()):
        raise ValueError(f"The requested matched families must seal before classifying: {missing}")

    variants = {}
    for variant in VARIANTS:
        deltas = {}
        for family in sorted(required[variant]):
            _, paired = candidate_score(family, runs[variant][family], runs["control"][family])
            if paired is None:
                raise ValueError(f"No paired estimate for {variant}/{family}")
            deltas[family] = {key: getattr(paired, key) * 100 for key in ("value", "low", "high")}
        total = fsum(delta["value"] for delta in deltas.values())
        wins = sum(delta["low"] > 0 for delta in deltas.values())
        classification = "negative" if total < 0 else "neutral" if wins == 0 and total < 1 else "keep"
        variants[variant] = {
            "delta_pp": total,
            "wins": wins,
            "classification": classification,
            "benchmark_deltas": deltas,
        }
        candidate_score.cache_clear()
    output = {"variants": variants, "runs": runs, "proofnet_skips": skipped}
    StoragePath(OUTPUT).write_text(json.dumps(output, indent=2) + "\n")
    for variant, entry in variants.items():
        print(f"LEAN_RETENTION {variant} {entry['delta_pp']:+.8f} {entry['wins']} {entry['classification']}", flush=True)


if __name__ == "__main__":
    main()
