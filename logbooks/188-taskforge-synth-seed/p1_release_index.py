# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build family and author cohorts from completed P1 evidence."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from p1_quality import WITHIN_FAMILY_FAMILIES, verify_export_entries
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import TaskSpec
from taskforge.model.workpiece import WORKPIECE, Generated

AUTHOR_MODELS = {
    "deepseek": "teacher-deepseek-v4.1-flash-1214",
    "mistral": "teacher-mistral-5-flash-preview",
}
REVIEW_ROLES = ("solver", "adversary", "solve_review", "validation_judge", "qc_review", "rl_judge")


def read(path):
    return json.loads(path.read_text())


def restore_originals(catalog, ids):
    source = next(row for row in catalog if row["id"] == "OpenAthena:pdbthink-rl/train/G01")
    filesystem, key = filesystem_for(source["final_tasks_uri"])
    originals = {}
    with filesystem.open(key, "rb", cache_type="none") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != source["final_tasks_sha256"]:
            raise ValueError("PDBThink Atlas snapshot changed")
        handle.seek(0)
        parquet = pq.ParquetFile(handle, pre_buffer=False)
        for batch in parquet.iter_batches(batch_size=4, use_threads=False, columns=["task_json"]):
            for row in batch.to_pylist():
                task = TaskSpec.model_validate_json(row["task_json"])
                if task.source.row in ids:
                    originals[task.source.row] = task
            if set(originals) == ids:
                break
    if set(originals) != ids:
        raise ValueError("A PDBThink repair original is missing from the pinned Atlas snapshot")
    return source, originals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--teacher-pins", type=Path, required=True, help="Confirmed deployment revisions by author role")
    parser.add_argument("--pdb-catalog", type=Path, help="Atlas catalog snapshot, required when exporting PDBThink")
    parser.add_argument("--judge-preflight", type=StoragePath, help="Judge export compatibility for this accepted index")
    parser.add_argument("--stage-before-l1", action="store_true", help="Stage L2 candidates while L1 is still running")
    parser.add_argument("--within-family", type=StoragePath, help="Generated-task semantic overlap receipt")
    args = parser.parse_args()
    runs = StoragePath(args.runs)
    decon = runs / "pre-release/decon"
    output = runs / "pre-release"
    l1_flags = set()
    if args.stage_before_l1:
        output = output / "l2-staging"
    else:
        l1_flags = set(read(decon / "seed-decon-encoder-cpu.json")["flagged_seed_ids"])
    l2 = read(decon / "l2-verdicts.json")
    pins = read(args.teacher_pins)
    if set(pins) != set(AUTHOR_MODELS) or not all(pins.values()):
        raise ValueError("Both teacher deployment revisions are required")
    accepted_index = (runs / "pre-release/accepted-index.json").read_bytes()
    entries = json.loads(accepted_index)
    unsupported = {}
    if args.judge_preflight is not None:
        preflight = read(args.judge_preflight)
        if preflight["accepted_index_sha256"] != hashlib.sha256(accepted_index).hexdigest():
            raise ValueError("Judge preflight evaluated a different accepted index")
        unsupported = preflight["unsupported"]
        submitted = {entry["workpiece"]: entry["final_digest"] for entry in entries}
        for path, finding in unsupported.items():
            if submitted.get(path) != finding["final_digest"]:
                raise ValueError(f"Judge preflight finding does not match its submission: {path}")
    screened = any(entry["family"] in WITHIN_FAMILY_FAMILIES for entry in entries)
    if screened and args.within_family is None:
        parser.error("Math and Physics releases require a within-family screen")
    overlap = read(args.within_family) if args.within_family is not None else {}
    eligible, attrition = [], Counter()
    for entry in entries:
        path = entry["workpiece"]
        if entry["family"] in WITHIN_FAMILY_FAMILIES and path in overlap["withheld"]:
            attrition["overlap_within_family"] += 1
        elif path in l1_flags:
            attrition["l1"] += 1
        elif l2[path]["verdict"] != "INDEPENDENT":
            attrition[l2[path]["verdict"]] += 1
        elif path in unsupported:
            attrition[unsupported[path]["reason"]] += 1
        else:
            eligible.append(entry)
    if screened:
        verify_export_entries(eligible, overlap)
    repair_seed = {}
    for entry in eligible:
        if entry["family"] == "pdbthink":
            resource = StoragePath(entry["proposal"].removesuffix(".proposal.json") + ".resources/seed/distance.json")
            if resource.exists():
                repair_seed[entry["workpiece"]] = read(resource)
    if repair_seed:
        if args.pdb_catalog is None:
            parser.error("PDBThink repair provenance requires --pdb-catalog")
        pdb_source, originals = restore_originals(
            read(args.pdb_catalog), {row["source_row"] for row in repair_seed.values()}
        )
    cohorts = defaultdict(list)
    difficulty = defaultdict(Counter)
    for entry in eligible:
        path = entry["workpiece"]
        author = entry["author_role"]
        counterpart = "mistral" if author == "deepseek" else "deepseek"
        roles = {"author": {"model": AUTHOR_MODELS[author], "revision": pins[author]}}
        roles.update(
            {role: {"model": AUTHOR_MODELS[counterpart], "revision": pins[counterpart]} for role in REVIEW_ROLES}
        )
        workpiece = WORKPIECE.validate_json(StoragePath(path).read_bytes())
        if workpiece.submission is None or entry["final_digest"] != workpiece.submission.digest:
            raise ValueError("Final submission no longer matches the independent decontamination receipt")
        origin = workpiece.origin
        if original_workpiece := entry.get("original_workpiece"):
            origin = WORKPIECE.validate_json(StoragePath(original_workpiece).read_bytes()).origin
        upstream = None
        extra = {}
        mode = "synth"
        if seed := repair_seed.get(path):
            mode = "repair"
            original = originals[seed["source_row"]]
            original_path = runs / "pre-release" / "repair-originals" / (entry["final_digest"] + ".task.json")
            original_path.write_text(original.model_dump_json())
            upstream = {
                "id": pdb_source["id"],
                "revision": pdb_source["dataset_revision"],
                "license": "apache-2.0",
                "restricted": False,
                "source_row": seed["source_row"],
                "source_group": seed["source_group"],
            }
            extra = {"original": str(original_path), "repo_paths": []}
        elif isinstance(origin, Generated):
            reference = origin.proposal.header.source
            upstream = {"ref": reference.ref, "content_hash": reference.hash}
            resources = StoragePath(entry["proposal"].removesuffix(".proposal.json") + ".resources")
            for name in origin.proposal.header.resources:
                if name not in ("seed/fact.json", "seed/paper.json", "seed/evidence.json", "seed/window.json"):
                    continue
                evidence = read(resources / name)
                fields = (
                    "url",
                    "arxiv",
                    "doi",
                    "credit",
                    "title",
                    "license",
                    "copyright",
                    "filler_license",
                    "citations",
                )
                upstream.update({field: evidence[field] for field in fields if field in evidence})
                upstream["source_receipt"] = str(resources / name)
        family = entry["family"]
        if family in WITHIN_FAMILY_FAMILIES:
            extra["within_family_receipt"] = str(args.within_family)
        measured = workpiece.difficulty
        difficulty[family][measured.band.name if measured is not None else "UNMEASURED"] += 1
        cohorts[family, mode, author].append(
            {
                "workpiece": path,
                "final_digest": entry["final_digest"],
                "family": family,
                "benchmark": family,
                "mode": mode,
                "roles": roles,
                "l2_verdict": "INDEPENDENT",
                "upstream": upstream,
                **extra,
            }
        )
    indexed = []
    for (family, mode, author), rows in sorted(cohorts.items()):
        file = output / "release-index" / f"{family}-{mode}-{author}.jsonl"
        file.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        indexed.append({"family": family, "mode": mode, "author": author, "rows": len(rows), "index": str(file)})
    report = {
        "accepted": len(entries),
        "staged" if args.stage_before_l1 else "eligible": len(eligible),
        "l1": "pending" if args.stage_before_l1 else "complete",
        "withheld": attrition,
        "difficulty_by_family": difficulty,
        "cohorts": indexed,
    }
    (output / "release-index.json").write_text(json.dumps(report, sort_keys=True, indent=2))
    print("P1_RELEASE_INDEX", json.dumps({key: value for key, value in report.items() if key != "cohorts"}), flush=True)


if __name__ == "__main__":
    main()
