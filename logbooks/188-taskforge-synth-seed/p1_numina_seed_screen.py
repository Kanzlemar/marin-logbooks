# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the two Numina seed samples against the pinned #188 held-outs."""

import argparse
import json
from collections import Counter

from decon_variants import reference_rows, retrieval, scan
from marin.datakit.decon_keys import text_stream
from rigging.filesystem.storage_path import StoragePath

FAMILIES = ("imo-answerbench", "imo-proofbench")


def read(path):
    return json.loads(path.read_bytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numina", type=StoragePath)
    parser.add_argument("references", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--resume-lexical", action="store_true")
    args = parser.parse_args()
    seeds = []
    for family in FAMILIES:
        source = read(args.numina / family / "sample.json")
        if len(source) != 1000 or len({row["seed_id"] for row in source}) != len(source):
            raise ValueError(f"The sealed capacity sample for {family} is incomplete")
        seeds.extend(
            {"id": f"{family}/{row['seed_id']}", "family": family, "text": row["text"], "repair": False}
            for row in source
        )
    seed_path = args.output / "seed-screen-input.json"
    if args.resume_lexical:
        if read(seed_path) != seeds:
            raise ValueError("The existing lexical receipt was built for a different sample")
    else:
        seed_path.write_text(json.dumps(seeds, ensure_ascii=False))
    manifest = read(args.references / "_manifest.json")
    heldout = {
        text_stream(row["text"]) for entry in manifest["benchmarks"] for row in reference_rows(args.references, entry)
    }
    exact = Counter(seed["family"] for seed in seeds if text_stream(seed["text"]) in heldout)
    lexical = (
        read(args.output / "seed-decon.json") if args.resume_lexical else scan(str(args.output), str(args.references))
    )
    if lexical["references"] != {item["name"]: item["expected_records"] for item in manifest["benchmarks"]}:
        raise ValueError("The lexical receipt used a different held-out manifest")
    receipt = {"exact_matches": dict(exact), "lexical_candidate_counts": lexical["families"], "sampled": len(seeds)}
    (args.output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    print("P1_NUMINA_SAMPLE_SCREEN", json.dumps(receipt, sort_keys=True), flush=True)
    retrieval(str(args.output), str(args.references), top_k=5)


if __name__ == "__main__":
    main()
