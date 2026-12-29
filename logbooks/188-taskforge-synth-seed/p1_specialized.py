# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write and screen a P1 family from original or licensed source records."""

import json
from collections import Counter
from dataclasses import replace
from random import Random

from chat_proposals import chat_proposal
from decon_variants import retrieval, scan
from families import CHAT_FAMILIES
from p1_quality import AUTHORING_CHECKS
from p1_seeds import ROOT
from rigging.filesystem.storage_path import StoragePath
from taskforge.model.content_hash import digest
from taskforge.model.proposal import Grounding, parse, render

REFERENCES = ROOT / "t6/writer-references-v1"
OUTPUT = ROOT / "p1/chat-specialized-v1"
TARGET = 50
TEMPLATE_CAP = 2
MC_OPTION_COUNTS = {
    "genomeqa": 4,
    "gpqa-diamond": 4,
    "longbench-v2": 4,
    "supergpqa-2500": 8,
}


def render_proposals(name, records, instruction, *, output: StoragePath) -> tuple[list[dict], list[dict]]:
    family = next(family for family in CHAT_FAMILIES if family.name == name)
    root = output / name
    if (root / "sample.json").exists():
        raise ValueError(f"Already screened {name}; choose a fresh output")
    samples, seeds = [], []
    rng = Random(1881432)
    positions = []
    for rank, record in enumerate(records, 401):
        if name in MC_OPTION_COUNTS:
            size = MC_OPTION_COUNTS[name]
            if not positions:
                positions = list("ABCDEFGHIJ"[:size])
                rng.shuffle(positions)
            record = {**record, "mc_option_count": size, "mc_key_position": positions.pop()}
        original = chat_proposal(family, rank)
        header = replace(
            original.header,
            source=replace(original.header.source, ref=record["ref"], hash=digest(record)),
            grounding=Grounding.GROUNDED,
            resources=("seed/evidence.json",),
            null_reason=None,
        )
        sections = (
            ("Task", instruction + " " + AUTHORING_CHECKS),
            (
                "Realism and workflow",
                family.workflow + " Ground the work in the attached seed without copying briefing phrases.",
            ),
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
        sample = {"rank": rank, "proposal": str(path)}
        if "seed_qualification" in record:
            sample.update(seed_id=record["seed_id"], seed_qualification=record["seed_qualification"])
        if template := record.get("template_key"):
            sample["template_key"] = template
        samples.append(sample)
        seeds.append({"id": header.id, "family": name, "repair": False, "repository": None, "text": record["screen"]})
    (root / "seed-screen-input.json").write_text(json.dumps(seeds))
    print("P1_SPECIALIZED_RENDERED", name, len(seeds), flush=True)
    (root / "rendered-sample.json").write_text(json.dumps(samples))
    return samples, seeds


def seal_proposals(name: str, root: StoragePath, samples: list[dict], seeds: list[dict], flags: set[str]) -> None:
    selected = []
    templates = Counter()
    for row, seed in zip(samples, seeds, strict=True):
        template = row.get("template_key")
        if seed["id"] in flags or (template and templates[template] >= TEMPLATE_CAP):
            continue
        selected.append(row)
        if template:
            templates[template] += 1
        if len(selected) == TARGET:
            break
    print("P1_SPECIALIZED_ADMISSION", name, len(selected), "flags", len(flags), flush=True)
    if len(selected) != TARGET:
        raise ValueError(f"{name} has {len(selected)} clean inputs; need {TARGET}")
    (root / "sample.json").write_text(
        json.dumps({"sample": selected, "template_cap": TEMPLATE_CAP, "template_counts": templates})
    )


def admit(
    name,
    records,
    instruction,
    *,
    output: StoragePath = OUTPUT,
    refs: StoragePath = REFERENCES,
    screened: frozenset[str] | None = None,
) -> None:
    samples, seeds = render_proposals(name, records, instruction, output=output)
    root = output / name
    if screened is None:
        flags = set(scan(str(root), str(refs), device="cpu")["flagged_seed_ids"])
        retrieval(str(root), str(refs))
    else:
        flags = {seed["id"] for row, seed in zip(samples, seeds, strict=True) if row["seed_id"] not in screened}
    seal_proposals(name, root, samples, seeds, flags)
