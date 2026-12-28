# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generate independent grids and check bounded rule uniqueness before authoring."""

import hashlib
import itertools
import json
import random
import tarfile
from io import BytesIO
from urllib.request import Request, urlopen

import numpy as np
from p1_specialized import admit

from experiments.evaluation.benchmarks.arc_agi import ARC_AGI_2_SHA256, ARC_AGI_2_URL

ARC1 = "https://codeload.github.com/fchollet/ARC-AGI/tar.gz/399030444e0ab0cc8b4e199870fb20b863846f34"
RULES = tuple(itertools.product(range(8), range(6), ("all", "inside", "perimeter"), (False, True)))


def grid_hash(grid):
    return hashlib.sha256(json.dumps(grid, separators=(",", ":")).encode()).hexdigest()


def reference_hashes():
    hashes = set()
    for url, expected in ((ARC1, None), (ARC_AGI_2_URL, ARC_AGI_2_SHA256)):
        with urlopen(Request(url, headers={"User-Agent": "Marin ARC decontamination audit"}), timeout=60) as handle:
            archive = handle.read()
        digest = hashlib.sha256(archive).hexdigest()
        if expected and digest != expected:
            raise ValueError("ARC-AGI-2 archive hash changed")
        total = 0
        with tarfile.open(fileobj=BytesIO(archive), mode="r:gz") as tar:
            for member in tar:
                parts = member.name.split("/")
                if len(parts) != 4 or parts[1] != "data" or parts[2] not in ("training", "evaluation"):
                    continue
                if not member.isfile() or not member.name.endswith(".json"):
                    continue
                handle = tar.extractfile(member)
                assert handle is not None
                task = json.load(handle)
                total += 1
                for pair in (*task["train"], *task["test"]):
                    for grid in (pair["input"], pair["output"]):
                        hashes.add(grid_hash(grid))
        if not total:
            raise ValueError("No ARC tasks found in the pinned archive")
        print("P1_ARC_STRUCTURAL_REFERENCE", url, digest, total, flush=True)
    return hashes


def transform(grid, rule):
    geometry, offset, mask, expand = rule
    oriented = np.rot90(grid, geometry % 4)
    if geometry >= 4:
        oriented = oriented[:, ::-1]
    colored = np.where(oriented, (oriented - 1 + offset) % 9 + 1, 0)
    if mask == "inside":
        colored[[0, -1], :] = 0
        colored[:, [0, -1]] = 0
    elif mask == "perimeter":
        colored[1:-1, 1:-1] = 0
    if expand:
        colored = np.repeat(np.repeat(colored, 2, axis=0), 2, axis=1)
    return colored


def new_grid(rng):
    height, width = rng.randint(4, 7), rng.randint(4, 7)
    palette = rng.sample(range(1, 10), rng.randint(3, 5))
    return np.array(rng.choices([0, *palette], weights=[5, *([1] * len(palette))], k=height * width)).reshape(
        height, width
    )


def records():
    used = reference_hashes()
    rng = random.Random(18831)
    for rule in rng.sample(RULES, len(RULES)):
        train = [new_grid(rng) for _ in range(3)]
        test = new_grid(rng)
        outputs = [transform(grid, rule) for grid in train]
        possible = set(RULES)
        for grid, result in zip(train, outputs, strict=True):
            possible = {candidate for candidate in possible if np.array_equal(transform(grid, candidate), result)}
        if possible != {rule}:
            continue
        reference = transform(test, rule)
        cells = [grid.tolist() for grid in (*train, *outputs, test, reference)]
        hashes = set(map(grid_hash, cells))
        if len(hashes) != len(cells) or used & hashes:
            continue
        used.update(hashes)
        examples = [
            {"input": grid.tolist(), "output": result.tolist()} for grid, result in zip(train, outputs, strict=True)
        ]
        record = {"train": examples, "test": test.tolist(), "answer": reference.tolist()}
        yield {
            **record,
            "rule": rule,
            "grid_sha256": sorted(hashes),
            "programs_consistent_with_examples": 1,
            "ref": f"original-grid:{grid_hash(test.tolist())}",
            "screen": json.dumps(record, separators=(",", ":")),
        }


def main():
    admit(
        "arc-agi-2",
        itertools.islice(records(), 65),
        "Write a few-shot grid induction task using the exact provided training pairs and test input. "
        "Keep the rule and reference private. Use Verifyit structured_exact for the JSON grid "
        "and independently verify it with the supplied deterministic rule.",
    )


if __name__ == "__main__":
    main()
