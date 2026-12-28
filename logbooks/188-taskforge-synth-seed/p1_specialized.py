# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write and screen a P1 family from original or licensed source records."""

import json
from dataclasses import replace

from chat_proposals import chat_proposal
from decon_variants import retrieval, scan
from families import CHAT_FAMILIES
from rigging.filesystem.storage_path import StoragePath
from taskforge.content_hash import digest
from taskforge.proposal import Grounding, parse, render

ROOT = StoragePath("s3://marin-us-east-02a/marin/users/benfeuer/taskforge-188")
REFERENCES = ROOT / "t6/writer-references-v1"
OUTPUT = ROOT / "p1/chat-specialized-v1"
TARGET = 50


def admit(name, records, instruction, *, output=OUTPUT, refs=REFERENCES):
    family = next(family for family in CHAT_FAMILIES if family.name == name)
    root = output / name
    if (root / "sample.json").exists():
        raise ValueError(f"Already screened {name}; choose a fresh output")
    samples, seeds = [], []
    for rank, record in enumerate(records, 401):
        original = chat_proposal(family, rank)
        header = replace(
            original.header,
            source=replace(original.header.source, ref=record["ref"], hash=digest(record)),
            grounding=Grounding.GROUNDED,
            resources=("seed/evidence.json",),
            null_reason=None,
        )
        sections = (
            ("Task", instruction),
            ("Realism and workflow", family.workflow + " Preserve the supplied setting in exact chat."),
            ("Research plan", "None. Read the checked source and reference in /seed/evidence.json."),
            ("Build plan", family.build + " Follow the source evidence and reproduce all reference checks."),
            ("Grader design and controls", family.grader + " Include positive, negative, and malformed controls."),
            ("Risks and null conditions", family.null + " Stop if evidence cannot support the verifier."),
        )
        proposal = replace(
            original, header=header, body="\n\n".join(f"## {title}\n\n{body}" for title, body in sections)
        )
        document = render(proposal)
        parse(document)
        stem = f"slot-{rank:03d}"
        path = root / f"{stem}.proposal.json"
        path.write_text(document)
        (root / f"{stem}.resources/seed/evidence.json").write_text(json.dumps(record, sort_keys=True))
        samples.append({"rank": rank, "proposal": str(path)})
        seeds.append({"id": header.id, "family": name, "repair": False, "repository": None, "text": record["screen"]})
    (root / "seed-screen-input.json").write_text(json.dumps(seeds))
    print("P1_SPECIALIZED_RENDERED", name, len(seeds), flush=True)
    flags = set(scan(str(root), str(refs), device="cpu")["flagged_seed_ids"])
    retrieval(str(root), str(refs))
    selected = [row for row, seed in zip(samples, seeds, strict=True) if seed["id"] not in flags][:TARGET]
    print("P1_SPECIALIZED_ADMISSION", name, len(selected), "flags", len(flags), flush=True)
    if len(selected) != TARGET:
        raise ValueError(f"{name} has {len(selected)} clean inputs; need {TARGET}")
    (root / "sample.json").write_text(json.dumps({"sample": selected}))
