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


def screen_rows(family, sample):
    if len(sample) != 1000 or len({row["seed_id"] for row in sample}) != len(sample):
        raise ValueError(f"The sealed capacity sample for {family} is incomplete")
    return [
        {"id": f"{family}/{row['seed_id']}", "family": family, "text": row["text"], "repair": False}
        for row in sample
    ]


def screen_sample(seeds, references, output, *, resume_lexical=False):
    seed_path = output / "seed-screen-input.json"
    if resume_lexical:
        if read(seed_path) != seeds:
            raise ValueError("The existing lexical receipt was built for a different sample")
    else:
        seed_path.write_text(json.dumps(seeds, ensure_ascii=False))
    manifest = read(references / "_manifest.json")
    heldout = {
        text_stream(row["text"]) for entry in manifest["benchmarks"] for row in reference_rows(references, entry)
    }
    exact = Counter(seed["family"] for seed in seeds if text_stream(seed["text"]) in heldout)
    lexical = (
        read(output / "seed-decon.json") if resume_lexical else scan(str(output), str(references))
    )
    if lexical["references"] != {item["name"]: item["expected_records"] for item in manifest["benchmarks"]}:
        raise ValueError("The lexical receipt used a different held-out manifest")
    receipt = {"exact_matches": dict(exact), "lexical_candidate_counts": lexical["families"], "sampled": len(seeds)}
    (output / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    retrieval(str(output), str(references), top_k=5)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numina", type=StoragePath)
    parser.add_argument("references", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--resume-lexical", action="store_true")
    args = parser.parse_args()
    seeds = [
        row
        for family in FAMILIES
        for row in screen_rows(family, read(args.numina / family / "sample.json"))
    ]
    receipt = screen_sample(seeds, args.references, args.output, resume_lexical=args.resume_lexical)
    print("P1_NUMINA_SAMPLE_SCREEN", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
