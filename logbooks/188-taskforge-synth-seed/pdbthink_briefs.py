# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
from chat_proposals import chat_proposal
from decon_variants import scan
from families import CHAT_FAMILIES
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import resource_bytes
from taskforge.content_hash import digest
from taskforge.proposal import Grounding, parse, render


def geometry(task):
    user = next(event.content for event in task.context.events if event.role == "user")
    if len(user) > 50_000:
        return None
    files = {file.path: file for file in task.resources.verifier}
    gold = json.loads(resource_bytes(files["gold.json"]))
    parameters = gold["parameters"]
    if gold["answer_schema"] != "distance":
        return None
    coordinates = []
    labels = (parameters["atom1"], parameters["atom2"])
    for name in labels:
        chain, residue, atom = name.split(":")
        selected = [
            line
            for line in user.splitlines()
            if line.startswith(("ATOM  ", "HETATM"))
            and line[21].strip() == chain
            and line[22:27].strip() == residue[1:]
            and line[12:16].strip() == atom
        ]
        if len(selected) != 1:
            return None
        coordinates.append(tuple(float(selected[0][start : start + 8]) for start in (30, 38, 46)))
    distance = math.dist(*coordinates)
    expected = gold["gold_answer"]["value"]
    tolerance = parameters["tolerance"]
    if abs(distance - expected) > tolerance:
        return None
    return {
        "prompt": user,
        "labels": labels,
        "coordinates": coordinates,
        "calculated_distance": distance,
        "reference_distance": expected,
        "tolerance": tolerance,
    }


def sample(source, count):
    fs, path = filesystem_for(source["final_tasks_uri"])
    used = set()
    with fs.open(path, "rb", cache_type="none") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != source["final_tasks_sha256"]:
            raise ValueError("Pinned PDBThink source differs from its Atlas receipt")
        stream.seek(0)
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        for batch in parquet.iter_batches(batch_size=1, columns=["task_json"], use_threads=False):
            task = TaskSpec.model_validate_json(batch.to_pylist()[0]["task_json"])
            group = task.labels["source_group"]
            if task.labels["split"] != "train" or task.labels["family"] != "G01" or group in used:
                continue
            if (evidence := geometry(task)) is not None:
                evidence.update(
                    source_id=source["id"],
                    dataset_revision=source["dataset_revision"],
                    source_row=task.source.row,
                    source_group=group,
                )
                yield evidence
                used.add(group)
                if len(used) == count:
                    return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--catalog", type=Path, default=Path("_taskforge188/chat-atlas.json"))
    args = parser.parse_args()
    root = StoragePath(args.output)
    catalog = json.loads(args.catalog.read_text())
    source = next(row for row in catalog if row["id"] == "OpenAthena:pdbthink-rl/train/G01")
    family = next(family for family in CHAT_FAMILIES if family.name == "pdbthink")
    candidates = []
    seeds = []
    for rank, evidence in enumerate(sample(source, args.count + args.skip), 1):
        if rank <= args.skip:
            continue
        original = chat_proposal(family, rank)
        identity = f"pdbthink/repair/{rank:03d}"
        source_ref = replace(
            original.header.source, ref="repair:" + source["id"] + "/" + evidence["source_row"], hash=digest(evidence)
        )
        header = replace(
            original.header,
            id=identity,
            source=source_ref,
            grounding=Grounding.GROUNDED,
            resources=("seed/distance.json",),
            null_reason=None,
        )
        body = (
            "## Task\n\nRetain the geometry problem and repair the verifier from /seed/distance.json. "
            "The question measures one distance in a supplied coordinate table.\n\n"
            "## Realism and workflow\n\nThe solver reads coordinates in exact chat and submits a final distance. "
            "Focus on geometric reasoning.\n\n"
            "## Research plan\n\nNone. Use the supplied coordinate records and computed reference.\n\n"
            "## Build plan\n\nRecompute the Euclidean distance from the identified atom positions. "
            "Keep the original rounding requirement.\n\n"
            "## Grader design and controls\n\nGrade with a numeric verifier matching the supplied tolerance. "
            "Check the reference, a nearby incorrect distance, and a malformed final reply.\n\n"
            "## Risks and null conditions\n\nAbandon if the positions are ambiguous "
            "or the reference cannot be reproduced."
        )
        document = render(replace(original, header=header, body=body))
        parse(document)
        path = root / f"slot-{rank:03d}.proposal.json"
        path.write_text(document)
        (root / f"slot-{rank:03d}.resources/seed/distance.json").write_text(json.dumps(evidence))
        candidates.append({"rank": rank, "proposal": str(path)})
        seeds.append(
            {"id": identity, "family": family.name, "repair": True, "repository": None, "text": evidence["prompt"]}
        )
    (root / "seed-screen-input.json").write_text(json.dumps(seeds))
    if not seeds:
        raise ValueError("No eligible, reproducible PDBThink source rows")
    classes = scan(str(root), args.references, device="cpu")
    flagged = set(classes["flagged_seed_ids"])
    admitted = [row for row, seed in zip(candidates, seeds, strict=True) if seed["id"] not in flagged]
    if admitted:
        (root / "sample.json").write_text(json.dumps({"sample": admitted}))
    print("P0_PDBTHINK_ADMISSION", json.dumps({"checked": len(seeds), "admitted": len(admitted), "flags": len(flagged)}))


if __name__ == "__main__":
    main()
