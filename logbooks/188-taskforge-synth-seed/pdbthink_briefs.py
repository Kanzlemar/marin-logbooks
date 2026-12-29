# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build independent geometry tasks from qualified public PDB coordinates."""

import argparse
import math

from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit
from rigging.filesystem.storage_path import StoragePath


def measurement(kind, points):
    """Compute the family reference directly from the source coordinates."""
    if kind == "distance":
        return math.dist(points[0], points[1])
    if kind == "angle":
        left = tuple(a - b for a, b in zip(points[0], points[1], strict=True))
        right = tuple(a - b for a, b in zip(points[2], points[1], strict=True))
        length = math.hypot(*left) * math.hypot(*right)
        if length == 0:
            raise ValueError("Coincident sites cannot define an angle")
        cosine = sum(a * b for a, b in zip(left, right, strict=True)) / length
        return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    if kind == "centroid-offset":
        axes = tuple(zip(*points[:-1], strict=True))
        center = tuple(math.fsum(axis) / len(axis) for axis in axes)
        return math.dist(center, points[-1])
    if kind == "bounding-box-diagonal":
        axes = tuple(zip(*points, strict=True))
        return math.dist(tuple(min(axis) for axis in axes), tuple(max(axis) for axis in axes))
    raise ValueError(f"Unknown coordinate measurement: {kind}")


def records(rows):
    for row in rows:
        atoms = row["coordinate_records"]
        if len(atoms) < 3 or len({atom["name"] for atom in atoms}) != len(atoms):
            continue
        points = [tuple(float(coordinate) for coordinate in atom["angstroms"]) for atom in atoms]
        if any(len(point) != 3 or not all(math.isfinite(value) for value in point) for point in points):
            continue
        kind = row["category"]
        try:
            expected = measurement(kind, points)
        except ValueError:
            continue
        yield {
            **authoring_record(row),
            "structure_id": row["structure_id"],
            "measure": kind,
            "atoms": atoms,
            "reference_value": f"{expected:.3f}",
            "units": "degrees" if kind == "angle" else "angstroms",
            "decimals": 3,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    parser.add_argument("--reuse-writer-screen", type=StoragePath)
    args = parser.parse_args()
    admit(
        "pdbthink",
        records(qualified_seed_rows(args.seed_manifest, "pdbthink")),
        "Create a geometric measurement using the supplied public coordinates, labels and measurement type. "
        "If needed, identify the reference points or centroid members unambiguously. Use the computed reference, "
        "state the units in the question and require the final answer to have exactly three decimal places. "
        "Use the same precision in the authored reference and verifier. A list of possible values must earn zero.",
        output=args.output,
        screened_writer=args.reuse_writer_screen,
    )


if __name__ == "__main__":
    main()
