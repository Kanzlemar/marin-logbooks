# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
from dataclasses import replace

from chat_proposals import chat_proposal
from decon_variants import reference_rows, scan
from families import CHAT_FAMILIES
from marin.datakit.decon_keys import text_stream
from rigging.filesystem.storage_path import StoragePath
from taskforge.content_hash import digest
from taskforge.proposal import Grounding, parse, render

FACTS = (
    {
        "page": "Glasgow_Subway",
        "entity": "Glasgow Subway",
        "question": "On what date did the modernised Glasgow Subway reopen to passengers?",
        "answer": "16 April 1980",
        "quote": "the actual reopening to passengers did not occur until 16 April 1980",
    },
    {
        "page": "Whipple_Museum_of_the_History_of_Science",
        "entity": "Whipple Museum",
        "question": "In what year did Robert Whipple donate the collection that founded Cambridge's Whipple Museum?",
        "answer": "1944",
        "quote": "founded in 1944, when Robert Whipple presented his collection of scientific instruments",
    },
    {
        "page": "Johann_Palisa",
        "entity": "253 Mathilde",
        "question": "Which spacecraft visited asteroid 253 Mathilde in June 1997?",
        "answer": "NEAR Shoemaker",
        "quote": "visited by the NEAR Shoemaker spacecraft on 27 June 1997",
    },
    {
        "page": "Tresco_Abbey_Gardens",
        "entity": "Tresco Abbey Gardens",
        "question": "Who founded Tresco Abbey Gardens as a private garden?",
        "answer": "Augustus Smith",
        "quote": "established by the nineteenth-century proprietor of the islands, Augustus Smith",
    },
    {
        "page": "RRS_Discovery",
        "entity": "RRS Discovery",
        "question": "On what date was the Antarctic ship RRS Discovery launched into the Firth of Tay?",
        "answer": "21 March 1901",
        "quote": "launched into the Firth of Tay on 21 March 1901 by Lady Markham",
    },
)


def render_facts(root, facts=FACTS, start_rank=1):
    family = next(family for family in CHAT_FAMILIES if family.name == "simpleqa-verified")
    sample = []
    seeds = []
    for rank, fact in enumerate(facts, start_rank):
        assert fact["answer"].casefold() in fact["quote"].casefold()
        provenance = {
            **fact,
            "url": fact.get("url", "https://en.wikipedia.org/wiki/" + fact["page"]),
            "license": "CC-BY-SA-4.0",
            "accessed": "2026-12-27",
        }
        original = chat_proposal(family, rank)
        source = replace(original.header.source, ref=provenance["url"], hash=digest(provenance))
        header = replace(
            original.header,
            source=source,
            grounding=Grounding.GROUNDED,
            resources=("seed/fact.json",),
            null_reason=None,
        )
        body = (
            "## Task\n\nUse the sourced question and answer in /seed/fact.json to author one short-answer item. "
            "Respect the exact scope of the question. Ask for a fact and allow the solver to abstain.\n\n"
            "## Realism and workflow\n\nThe solver answers in exact chat without tools. "
            "Keep the source span and the answer in verifier evidence.\n\n"
            "## Research plan\n\nNone. The source span and URL are supplied in /seed/fact.json.\n\n"
            "## Build plan\n\nCheck the reference and independently check the accepted aliases. "
            "Use the shortest unambiguous phrasing.\n\n"
            "## Grader design and controls\n\nUse Verifyit judge labels A=1, B=0, C=0. "
            "Require passing answer and alias controls, and zero reward for a wrong fact and abstention.\n\n"
            "## Risks and null conditions\n\nAbandon if the source span does not support the exact requested fact."
        )
        proposal = replace(original, header=header, body=body)
        document = render(proposal)
        parse(document)
        path = root / "simpleqa-verified" / f"slot-{rank:03d}.proposal.json"
        path.write_text(document)
        sidecar = root / "simpleqa-verified" / f"slot-{rank:03d}.resources" / "seed/fact.json"
        sidecar.write_text(json.dumps(provenance, sort_keys=True))
        sample.append({"rank": rank, "proposal": str(path), "seed": header.id})
        seeds.append(
            {
                "id": header.id,
                "family": family.name,
                "repair": False,
                "repository": None,
                "text": fact["question"] + "\n" + fact["answer"],
                "entity": fact["entity"],
                "answer": fact["answer"],
            }
        )
    (root / "simpleqa-verified" / "candidates.json").write_text(json.dumps(sample))
    (root / "seed-screen-input.json").write_text(json.dumps(seeds))


def admit(root, references, facts=FACTS):
    scan(str(root), str(references), device="cpu")
    encoder = json.loads((root / "seed-decon-encoder-cpu.json").read_text())
    flagged = set(encoder["flagged_seed_ids"])
    manifest = json.loads((references / "_manifest.json").read_text())
    comparison = [
        text_stream(row["text"])
        for entry in manifest["benchmarks"]
        if entry["name"].startswith("simpleqa-verified")
        for row in reference_rows(references, entry)
    ]
    if not comparison:
        raise ValueError("SimpleQA verified reference rows are missing")
    candidates = json.loads((root / "simpleqa-verified" / "candidates.json").read_text())
    admitted = []
    for candidate, fact in zip(candidates, facts, strict=True):
        entity, answer, question = map(text_stream, (fact["entity"], fact["answer"], fact["question"]))
        if candidate["seed"] in flagged or any(
            question in text or (entity in text and answer in text) for text in comparison
        ):
            continue
        admitted.append({"rank": candidate["rank"], "proposal": candidate["proposal"]})
    report = {
        "candidates": len(candidates),
        "references": len(comparison),
        "encoder_flags": len(flagged),
        "admitted": len(admitted),
    }
    if admitted:
        (root / "simpleqa-verified" / "sample.json").write_text(json.dumps({"sample": admitted}))
    print("P0_SIMPLEQA_ADMISSION", json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--references", required=True)
    args = parser.parse_args()
    root = StoragePath(args.output)
    render_facts(root)
    admit(root, StoragePath(args.references))
