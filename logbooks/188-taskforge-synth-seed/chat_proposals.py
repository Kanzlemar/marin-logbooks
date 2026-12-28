# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render independent chat proposal briefs for the writer and canary."""

import argparse
import json

from families import CHAT_FAMILIES, FamilySpec
from rigging.filesystem.storage_path import StoragePath
from taskforge.model.content_hash import digest
from taskforge.model.proposal import (
    BuildItem,
    Environment,
    Grounding,
    ProposalHeader,
    ResearchNeed,
    SourceKind,
    SourceRef,
    TaskProposal,
    Verification,
    parse,
    render,
)

THEMES = {
    "gpqa-diamond": (
        "phase equilibria",
        "orbital mechanics",
        "optical interference",
        "statistical mechanics",
        "acoustics",
    ),
    "arc-agi-2": ("object count", "reflection", "color remap", "symmetry completion", "select and translate"),
    "simpleqa-verified": (
        "railway dates",
        "museum openings",
        "astronomical discoveries",
        "island geography",
        "maritime history",
    ),
    "facts-grounding-v2": ("zoning memo", "museum catalog", "equipment manual", "weather bulletin", "bus timetable"),
    "imo-answerbench": (
        "integer sequence",
        "rational equation",
        "lattice counting",
        "triangle ratio",
        "polynomial identity",
    ),
    "imo-proofbench": (
        "tiling invariant",
        "convex combination",
        "graph coloring",
        "divisibility",
        "geometric inequality",
    ),
    "genomeqa": (
        "base counts",
        "coordinate lookup",
        "transcription orientation",
        "exon interval arithmetic",
        "reference comparison",
    ),
    "physics-verified": (
        "coupled springs",
        "fluid columns",
        "diffraction",
        "mechanical resonance",
        "thermal conduction",
    ),
    "pdbthink": ("distance", "angle", "bounding box", "residue count", "coordinate centroid"),
    "frontierscience-olympiad": (
        "optical materials",
        "planetary motion",
        "atmospheric pressure",
        "heat transfer",
        "spectral lines",
    ),
    "frontierscience-research": (
        "sensor calibration",
        "ocean circulation",
        "remote sensing",
        "piezoelectric materials",
        "urban microclimate",
    ),
    "ifbench": ("table constraints", "line parity", "nested outline", "lexical budget", "sentence ordering"),
    "livecodebench": (
        "intervals",
        "graph distances",
        "dynamic programming",
        "array partitioning",
        "combinatorial counting",
    ),
    "mrcr": ("travel plans", "library catalogs", "garden calendars", "project meeting notes", "kitchen inventory"),
    "longbench-v2": ("committee minutes", "ship logs", "building records", "exhibition catalogs", "transit planning"),
    "multichallenge": ("meal planning", "itinerary changes", "inventory rules", "class schedules", "format retention"),
    "supergpqa-2500": ("economics", "geometry", "geography", "mechanics", "statistics"),
}
REQUIRES_SOURCE = frozenset({"simpleqa-verified", "genomeqa", "pdbthink", "frontierscience-research"})


def chat_proposal(family: FamilySpec, rank: int) -> TaskProposal:
    topic = THEMES[family.name][(rank - 1) % len(THEMES[family.name])]
    verification = (
        Verification.DECISION_MODEL
        if "judge" in family.grader
        else (
            Verification.CODE
            if ("ScriptGrader" in family.grader or "stdio" in family.grader)
            else Verification.ANSWER_IN_BOX
        )
    )
    headings = {
        "Task": (
            f"Create an original {topic} exercise. Include all material needed to answer it. "
            "Use a benign domain and independent content."
        ),
        "Realism and workflow": f"{family.workflow} The solver receives an exact chat prefix.",
        "Research plan": (
            "None. Use self-contained material. If a real source is required, use the attached vetted seed."
        ),
        "Build plan": family.build,
        "Grader design and controls": family.grader,
        "Risks and null conditions": family.null,
    }
    needs_source = family.name in REQUIRES_SOURCE
    return TaskProposal(
        ProposalHeader(
            id=f"{family.name}/synth/{rank:03d}",
            source=SourceRef(
                SourceKind.CAPABILITY, f"original-brief:{family.name}/{rank}", digest((family.name, topic))
            ),
            environment=Environment.REASONING,
            verification=verification,
            composite=(),
            grounding=Grounding.UNVERIFIED,
            research_need=ResearchNeed.NOT_NEEDED,
            research_reason="The exercise is independent and self-contained.",
            research=(),
            build=(BuildItem("reference", "Write and check the reference and at least three controls."),),
            resources=(),
            null_reason="Awaiting a vetted source seed." if needs_source else None,
        ),
        "\n\n".join(f"## {heading}\n\n{value}" for heading, value in headings.items()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = StoragePath(args.output)
    ready = {}
    for family in CHAT_FAMILIES:
        sample = []
        for rank in range(1, 6):
            proposal = chat_proposal(family, rank)
            document = render(proposal)
            parse(document)
            path = root / family.name / f"slot-{rank:03d}.proposal.json"
            path.write_text(document)
            if not proposal.header.null_reason:
                sample.append({"rank": rank, "proposal": str(path)})
        if sample:
            (root / family.name / "sample.json").write_text(json.dumps({"sample": sample}))
            ready[family.name] = len(sample)
    print("CHAT_WRITER_COUNTS", json.dumps(ready, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
