# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
from dataclasses import replace

from chat_proposals import chat_proposal
from decon_variants import reference_rows, scan
from families import CHAT_FAMILIES
from rigging.filesystem.storage_path import StoragePath
from taskforge.content_hash import digest
from taskforge.proposal import Grounding, parse, render

PAPERS = (
    (
        "2510.09806",
        "10.1017/pasa.2026.10194",
        "Desdoigts et al., 2026",
        "AMIGO: A data-driven calibration of the JWST interferometer",
        "The calibration jointly models optical propagation and detector readout. Charge migration and uncertain "
        "mask geometry are separate sources of residual error. The detector model predicts up-the-ramp reads.",
        "Design a bounded diagnostic that distinguishes a flux-dependent detector residual from mask geometry error.",
    ),
    (
        "2508.10178",
        "10.1029/2026JH001326",
        "Skákala, 2026",
        "Estimating Carbon Pools in the European Shelf Sea Environment",
        "The ensemble learns from a coupled physical and biogeochemical model. It uses observable atmospheric, "
        "river and marine inputs to estimate carbon pools where direct observations are limited.",
        "Ask how a held-out region or season could test reliability without equating ensemble spread to accuracy.",
    ),
    (
        "2506.04332v2",
        "10.3847/1538-3881/ae3714",
        "Aldoroty et al., 2026",
        "Initial Characterization of Stellar Photometry of Roman Images from the OpenUniverse Simulations",
        "The team reports stellar-flux repeatability between 0.6% and 1.2% in simulations. Subdividing a detector "
        "chip into eight regions improved recovery by up to 20%. The study finds different performance by filter.",
        "Ask how to test a one-percent repeatability requirement by region and filter with an explicit metric.",
    ),
    (
        "2509.12490",
        "10.1029/2025GL119340",
        "Duncan et al., 2026",
        "SamudrACE: Fast and Accurate Coupled Climate Modeling With 3D Ocean and Atmosphere Emulators",
        "The coupled emulator has six-hour atmospheric outputs and five-day ocean outputs at one-degree resolution. "
        "The authors report throughput of about 1,500 simulated years per day on one H100.",
        "Design a bounded calculation and an evaluation that separates throughput from long-run climate fidelity.",
    ),
    (
        "2602.09139v3",
        "10.3847/1538-4365/ae522c",
        "Hui et al., 2026",
        "Spectral Response of SPHEREx",
        "The ground calibration estimates pixel-level band centers. Uncertainty is under 1 nm in the first four bands "
        "and under 10 nm in the last two bands. Repeated Cat's Eye Nebula observations provide an in-flight check.",
        "Ask how to distinguish a wavelength calibration discrepancy from poor agreement in a noisy reference line.",
    ),
)


def write_papers(root, references, papers=PAPERS, start_rank=1):
    family = next(family for family in CHAT_FAMILIES if family.name == "frontierscience-research")
    manifest = json.loads((references / "_manifest.json").read_text())
    heldout = [
        row["text"].casefold()
        for entry in manifest["benchmarks"]
        if entry["name"].startswith(family.name)
        for row in reference_rows(references, entry)
    ]
    if not heldout:
        raise ValueError("FrontierScience Research reference rows are missing")
    candidates, seeds = [], []
    for rank, (arxiv, doi, authors, title, evidence, subproblem) in enumerate(papers, start_rank):
        if any(doi in text or arxiv.split("v")[0] in text or title.casefold() in text for text in heldout):
            continue
        provenance = {
            "arxiv": "https://arxiv.org/abs/" + arxiv,
            "doi": "https://doi.org/" + doi,
            "credit": authors,
            "title": title,
            "license": "CC-BY",
            "evidence": evidence,
            "bounded_subproblem": subproblem,
        }
        original = chat_proposal(family, rank)
        header = replace(
            original.header,
            source=replace(original.header.source, ref=provenance["doi"], hash=digest(provenance)),
            resources=("seed/paper.json",),
            grounding=Grounding.GROUNDED,
            null_reason=None,
        )
        body = (
            "## Task\n\nAuthor a research subproblem using the evidence and bounded subproblem in /seed/paper.json. "
            "Supply the model with all facts needed to answer.\n\n"
            "## Realism and workflow\n\nThe solver evaluates a method or measurement in exact chat. "
            "Keep claims within the scope of the supplied source.\n\n"
            "## Research plan\n\nNone. The open paper citation and evidence are supplied in /seed/paper.json.\n\n"
            "## Build plan\n\nWrite a reference with independently checkable steps and cite the supplied paper.\n\n"
            "## Grader design and controls\n\nUse a JudgeSpec checklist. Grade each substantive requirement and test "
            "the complete reference, a partially correct reply, an incorrect inference, and an unrelated reply.\n\n"
            "## Risks and null conditions\n\nAbandon when a rubric criterion cannot be supported "
            "from the supplied evidence."
        )
        document = render(replace(original, header=header, body=body))
        parse(document)
        path = root / f"slot-{rank:03d}.proposal.json"
        path.write_text(document)
        (root / f"slot-{rank:03d}.resources/seed/paper.json").write_text(json.dumps(provenance))
        candidates.append({"rank": rank, "proposal": str(path)})
        seeds.append(
            {
                "id": header.id,
                "family": family.name,
                "repair": False,
                "repository": None,
                "text": title + "\n" + evidence + "\n" + subproblem,
            }
        )
    (root / "seed-screen-input.json").write_text(json.dumps(seeds))
    classes = scan(str(root), str(references), device="cpu") if seeds else {"flagged_seed_ids": []}
    flagged = set(classes["flagged_seed_ids"])
    admitted = [row for row, seed in zip(candidates, seeds, strict=True) if seed["id"] not in flagged]
    if admitted:
        (root / "sample.json").write_text(json.dumps({"sample": admitted}))
    print("P0_RESEARCH_ADMISSION", json.dumps({"checked": len(seeds), "admitted": len(admitted), "flags": len(flagged)}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--references", required=True)
    args = parser.parse_args()
    write_papers(StoragePath(args.output), StoragePath(args.references))


if __name__ == "__main__":
    main()
