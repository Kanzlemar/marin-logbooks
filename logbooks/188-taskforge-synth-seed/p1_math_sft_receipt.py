# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join measured V9 and V10 SFT overlap to the frozen Numina selections."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256

from p1_numina_seed_screen import FAMILIES, read, screen_rows
from rigging.filesystem.storage_path import StoragePath

RELEASES = ("v9", "v10")
SHARDS = 8


def manifests(accepted_index: StoragePath) -> dict:
    qualified = defaultdict(set)
    for entry in read(accepted_index):
        packet = StoragePath(entry["proposal"].removesuffix(".proposal.json") + ".resources/seed/evidence.json")
        binding = read(packet)["seed_qualification"]
        qualified[entry["family"]].add((binding["manifest"], binding["sha256"]))
    selections = {}
    for family in FAMILIES:
        (url, digest), = qualified[family]
        manifest = StoragePath(url).read_bytes()
        if sha256(manifest).hexdigest() != digest:
            raise ValueError(f"The original math seed manifest changed for {family}")
        selections[family] = (url, digest, json.loads(manifest))
    return selections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accepted_index", type=StoragePath)
    parser.add_argument("overlap", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    source = manifests(args.accepted_index)
    sample = []
    for family, (_, _, selection) in source.items():
        capacity = StoragePath(selection["qualification"]["source_capacity_receipt"])
        sample.extend(screen_rows(family, read(capacity.parent / "sample.json")))
    seed_digest = sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest()
    receipt_path = args.overlap / "receipt.json"
    receipt = read(receipt_path)
    by_id = {seed["id"]: seed["text"] for seed in sample}
    checkpoint_counts = {}
    for shard in range(SHARDS):
        aggregate = read(args.overlap / "parts" / f"{shard:02d}.json")
        if (aggregate["shard"], aggregate["shards"], aggregate["scope"]) != (shard, SHARDS, None):
            raise ValueError("The merged SFT receipt references a different partition or scan scope")
        if any(key not in by_id for matches in aggregate["matches"].values() for key in matches):
            raise ValueError("An SFT match refers to a seed outside the reconstructed sample")
        # Completed legacy partitions were reused before per-cache checkpointing was added.
        checkpoints = tuple((args.overlap / "cache-parts" / f"{shard:02d}" / "*.json").glob())
        checkpoint_counts[shard] = len(checkpoints)
        for checkpoint in checkpoints:
            cache_id = checkpoint.name.removesuffix(".json")
            if cache_id not in receipt["caches"] or read(checkpoint)["binding"] != {
                "cache": cache_id,
                "scope": None,
                "seed_digest": seed_digest,
                "shard": shard,
                "shards": SHARDS,
            }:
                raise ValueError("An SFT partition used a different cache view, sample or scan scope")

    rows = []
    counts = defaultdict(Counter)
    selected = {}
    for family, (manifest, digest, selection) in source.items():
        selected[family] = {"manifest": manifest, "sha256": digest}
        for row in selection["rows"]:
            seed_id = row["seed_id"]
            key = f"{family}/{seed_id}"
            if sha256(by_id[key].encode()).hexdigest() != row["text_sha256"]:
                raise ValueError(f"The selected math seed differs from the SFT sample for {family}")
            releases = {version: receipt["matches"].get(version, {}).get(key) for version in RELEASES}
            for version, match in releases.items():
                counts[family][version] += match is not None
            rows.append({"family": family, "seed_id": seed_id, "sft_overlap": releases})
    result = {
        "measurement": str(receipt_path),
        "scan_sample_sha256": seed_digest,
        "cache_binding_coverage_by_shard": checkpoint_counts,
        "selected_manifests": selected,
        "matched_by_family": counts,
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, sort_keys=True))
    print("P1_MATH_SFT_SELECTION", len(rows), json.dumps(counts, sort_keys=True), checkpoint_counts, flush=True)


if __name__ == "__main__":
    main()
