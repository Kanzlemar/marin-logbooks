# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate three treatments on common documents and paired D1024 data seeds."""

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from .joint import METRICS, estimate, metrics
from .paired import _identity

analysis = import_module("logbooks.169-mochiko-context.analysis")
samples = import_module("logbooks.169-mochiko-context.conditional_ensemble")._samples
archive = import_module("logbooks.169-mochiko-context.repeat_262")
SEEDS = (262144, 262145, 262146)
ARMS = ("ordinary", "odds32", "global20")
MATCHED = (32, 64, 128, 254)
EARLY = (2, 4, 8, 16)
STEMS = ("x16-254-direct65-inherit", "x32-254-direct65-inherit", "x16-254-direct65-inherit-gattn2")
HASHES = (
    ("fc00ac45", "afb116cb", "2c090804"),
    ("27719854", "594b0a2f", "dfda5da3"),
    ("804e7246", "5d2a08cf", "91523821"),
)
CAPS = ["4k", "64k"]
SETTINGS = ("ctx262k", 1.48, 16384, 0.2, 1, 0, 0, None)


def checkpoint(seed: int, arm: str, step: int) -> str:
    j = ARMS.index(arm)
    run = f"grug/cg169-d1024-262k-{STEMS[j]}-{HASHES[SEEDS.index(seed)][j]}"
    return archive._checkpoint(run, 31064 + step)


def checked_scores(path: Path, expected: str, base: dict) -> dict:
    """Verify exact model, input bytes and token loss records before aggregation."""
    if _identity(path) != ("ctx262k", "d1024", expected, SETTINGS):
        raise ValueError(f"Checkpoint or attention mismatch in {path}")
    rows = analysis.read_scores(path)
    analysis._check_match(base, rows)
    with path.open() as stream:
        for r in map(json.loads, stream):
            key = r["source"], r["uid"], r["condition"]
            bits = np.asarray(r["token_bits"])
            if (
                bits.shape != (base[key].n_tokens,)
                or len(bits) != r["n_tokens"]
                or not np.isfinite(bits).all()
                or not np.isclose(bits.sum(), r["bits"], rtol=1e-8)
            ):
                raise ValueError(f"Token loss mismatch for {key} in {path}")
    return rows


def panel(scores: Path, corpus: Path, previous: Path, tag: str) -> tuple[dict, dict]:
    """Build source curves with common document draws across all checkpoints."""
    source, digest = archive.PANELS[tag]
    parent = previous / f"cg169-{tag}-d1024-65dir-a.jsonl"
    base = analysis._select(parent, CAPS, [source])
    analysis._check_corpus(corpus / f"m169-{tag}-v1.jsonl.gz", base, CAPS, [source], 0)
    if next(iter(base.values())).dataset_hash != digest or _identity(parent) != (
        "ctx262k",
        "d1024",
        archive._checkpoint("grug/cg169-d1024-65k-x16-768-direct4k-growing-c986e1cf", 31064),
        SETTINGS,
    ):
        raise ValueError(f"Invalid parent panel {tag}")
    files, keys, hashes = [base], [("parent", 0, 0)], {}
    for seed in SEEDS:
        for arm in ARMS:
            steps = EARLY + MATCHED if seed == SEEDS[0] else MATCHED
            for t in steps:
                path = scores / f"{arm}-{seed}-{source[0]}-u{t}.jsonl"
                files.append(checked_scores(path, checkpoint(seed, arm, t), base))
                keys.append((arm, seed, t))
                hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    draws = samples(base, [source], CAPS, files)[source]
    values = metrics(draws["4k"], draws["64k"], draws["full"]).swapaxes(0, 1)
    return dict(zip(keys, values, strict=True)), hashes


def speed(ordinary: np.ndarray, alternative: float, i: int) -> float | None:
    """Estimate matched tokens using only an adjacent rising, bracketing segment."""
    j = i if alternative >= ordinary[i] else i - 1
    if j < 0 or j + 1 >= len(ordinary) or ordinary[j] >= ordinary[j + 1]:
        return None
    if not ordinary[j] <= alternative <= ordinary[j + 1]:
        return None
    fraction = (alternative - ordinary[j]) / (ordinary[j + 1] - ordinary[j])
    return float(MATCHED[j] / MATCHED[i] * (MATCHED[j + 1] / MATCHED[j]) ** fraction)


def effects(base: np.ndarray, treatment: np.ndarray) -> dict:
    """Input axes are data seed, update, bootstrap draw, outcome."""
    delta = treatment - base
    paired = delta.mean(axis=0)
    result = {}
    for k, name in enumerate(METRICS):
        d = paired[..., k]
        early, late = d[:2].mean(axis=0), d[2:].mean(axis=0)
        errors = np.abs(d[2:] - early).mean(axis=0)
        zero = np.abs(d[2:]).mean(axis=0)
        item = {
            "effect": [estimate(v) for v in d],
            "per_seed": delta[:, :, 0, k].tolist(),
            "early": estimate(early),
            "late": estimate(late),
            "late_minus_early": estimate(late - early),
            "early_mae": estimate(errors),
            "zero_mae": estimate(zero),
            "mae_difference": estimate(errors - zero),
        }
        if name in ("gain4", "gain64"):
            y = base[:, :, 0, k].mean(axis=0)
            alt = treatment[:, :, 0, k].mean(axis=0)
            slope = y[1] - y[0]
            item["early_speed"] = float(np.exp2(early[0] / slope)) if slope > 0 else None
            item["equivalent_speed"] = [speed(y, v, i) for i, v in enumerate(alt)]
            # Diagnose whether the calibration slope and interpolation brackets are stable across documents.
            baseline_draws = base[..., k].mean(axis=0).T
            alternative_draws = treatment[..., k].mean(axis=0).T
            slopes = baseline_draws[:, 1] - baseline_draws[:, 0]
            item["ordinary_early_slope"] = estimate(slopes)
            item["rising_fraction"] = float(np.mean(slopes[1:] > 0))
            item["bracket_fraction"] = [
                float(
                    np.mean(
                        [
                            speed(line, value, i) is not None
                            for line, value in zip(baseline_draws[1:], alternative_draws[1:, i], strict=True)
                        ]
                    )
                )
                for i in range(len(MATCHED))
            ]
        result[name] = item
    return result


def summarize(data: dict) -> dict:
    curves = {a: np.stack([[data[a, s, t] for t in MATCHED] for s in SEEDS]) for a in ARMS}
    return {
        "parent": data["parent", 0, 0][0].tolist(),
        "levels": {a: x[:, :, 0, :].mean(axis=0).tolist() for a, x in curves.items()},
        "first_seed": {a: [data[a, SEEDS[0], t][0].tolist() for t in EARLY + MATCHED] for a in ARMS},
        "contrasts": {a: effects(curves["ordinary"], curves[a]) for a in ARMS[1:]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("scores", "corpus", "previous"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    sources, hashes = {}, {}
    for tag in archive.GROUPS["cross"]:
        data, digests = panel(args.scores, args.corpus, args.previous, tag)
        sources[archive.PANELS[tag][0]] = data
        hashes.update(digests)
    sources["equal"] = {k: (v + sources["code"][k]) / 2 for k, v in sources["book"].items()}
    print(
        json.dumps(
            dict(
                steps=MATCHED,
                seeds=SEEDS,
                metrics=METRICS,
                sha256=hashes,
                results={k: summarize(v) for k, v in sources.items()},
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
