# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import itertools
import json
import random
from dataclasses import replace

from chat_proposals import REQUIRES_SOURCE, THEMES, chat_proposal
from decon_variants import retrieval, scan
from families import CHAT_FAMILIES
from rigging.filesystem.storage_path import StoragePath
from taskforge.content_hash import digest
from taskforge.proposal import parse, render

ROOT = StoragePath("s3://marin-us-east-02a/marin/users/benfeuer/taskforge-188")
OUT = ROOT / "p1/chat-briefs-v1"
REFERENCES = ROOT / "t6/writer-references-v1"
TARGET = 50

CONTEXTS = (
    "a lab handoff",
    "a library catalog",
    "a workshop plan",
    "a museum inventory",
    "a training example",
    "a classroom notebook",
)
VARIANTS = ("direct comparison", "consistency check", "two-step derivation", "multi-case decision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-encoder", action="store_true")
    args = parser.parse_args()
    rng = random.Random(18802)
    p0 = json.loads((ROOT / "p0/chat-v1/p0-report.json").read_text())["families"]
    candidates = {}
    seeds = []
    for family in CHAT_FAMILIES:
        if family.name in REQUIRES_SOURCE:
            continue
        bias = p0.get(family.name, {}).get("band:too_easy", 0)
        topics = THEMES[family.name]
        cells = list(itertools.product(range(len(topics)), CONTEXTS, VARIANTS))
        cells.sort(key=lambda cell: rng.expovariate(1 + (0.1 * bias if cell[-1] == "two-step derivation" else 0)))
        family_candidates = []
        for ordinal, (topic, context, variant) in enumerate(cells[:60], 101):
            source_rank = (ordinal - 1) * len(topics) + topic + 1
            original = chat_proposal(family, source_rank)
            seed = f"{topics[topic]} in {context}. Use a {variant} while keeping the benchmark's required format."
            identity = f"{family.name}/p1/{ordinal:03d}"
            header = replace(
                original.header,
                id=identity,
                source=replace(original.header.source, ref=f"original-brief:{identity}", hash=digest((identity, seed))),
            )
            parts = original.body.split("\n\n", 2)
            parts[1] += f"\n\nUse this independent setting: {seed}"
            document = render(replace(original, header=header, body="\n\n".join(parts)))
            parse(document)
            path = OUT / family.name / f"slot-{ordinal:03d}.proposal.json"
            path.write_text(document)
            family_candidates.append((identity, {"rank": ordinal, "proposal": str(path)}))
            seeds.append({"id": identity, "family": family.name, "repair": False, "repository": None, "text": seed})
        candidates[family.name] = family_candidates
    (OUT / "seed-screen-input.json").write_text(json.dumps(seeds))
    if args.resume_encoder:
        encoder = json.loads((OUT / "seed-decon-encoder-cpu.json").read_text())
    else:
        encoder = scan(str(OUT), str(REFERENCES), device="cpu")
    if sum(family["submitted"] for family in encoder["families"].values()) != len(seeds):
        raise ValueError("Encoder receipt has a different number of sources")
    flagged = set(encoder["flagged_seed_ids"])
    retrieval(str(OUT), str(REFERENCES))
    counts = {}
    for family, rows in candidates.items():
        sample = [row for identity, row in rows if identity not in flagged][:TARGET]
        (OUT / family / "sample.json").write_text(json.dumps({"sample": sample}))
        counts[family] = len(sample)
    receipt = {"admitted": counts, "source_supplements": sorted(REQUIRES_SOURCE), "encoder_flags": len(flagged)}
    (OUT / "admission.json").write_text(json.dumps(receipt, sort_keys=True))
    print("P1B_GENERATED_ADMISSION", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
