# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recompute matched-speed Paloma gaps from the nine published endpoints."""

import json
from itertools import pairwise
from pathlib import Path
from statistics import median

CONTEXT = 4096
SPAN = 256
EARLY = 8
EARLY_TARGETS = (CONTEXT // SPAN) * EARLY - 1
OTHER_TARGETS = CONTEXT - 1 - EARLY_TARGETS


def matched_losses(speed: float, controls: list[tuple[float, float, float]]) -> tuple[float, float]:
    """Interpolate overall and first-eight loss only between neighboring measured controls."""
    for (slow, overall, early), (fast, other_overall, other_early) in pairwise(controls):
        if slow <= speed <= fast:
            weight = (speed - slow) / (fast - slow)
            return overall + weight * (other_overall - overall), early + weight * (other_early - early)
    raise ValueError(f"No dense bracket at {speed:.2f} tokens/s")


def main() -> None:
    data = json.loads(Path(__file__).with_name("measurements.json").read_text())
    controls = sorted(
        (median(run["tokens_per_second"]), run["nll"], run["first_eight_256"])
        for run in data["runs"]
        if run["variant"].startswith("dense")
    )
    print("Model and recipe width | tok/s | NLL | first 8 | H100-h | dense NLL | gap | first 8 gap | rest gap")
    for run in sorted(data["runs"], key=lambda row: row["nll"]):
        speed = median(run["tokens_per_second"])
        hours = run["optimizer_seconds"] * data["training_gpus"] / 3600
        loss, early = run["nll"], run["first_eight_256"]
        name = f"{run['variant']} d{run['recipe_width']}"
        line = f"{name} | {speed:.2f} | {loss:.5f} | {early:.5f} | {hours:.4f}"
        if name.startswith("memor-"):
            dense, dense_early = matched_losses(speed, controls)
            gap, early_gap = loss - dense, early - dense_early
            rest = ((CONTEXT - 1) * gap - EARLY_TARGETS * early_gap) / OTHER_TARGETS
            line += f" | {dense:.5f} | {gap:+.5f} | {early_gap:+.5f} | {rest:+.5f}"
        print(line)


if __name__ == "__main__":
    main()
