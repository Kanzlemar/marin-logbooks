# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ground the four P1 science authoring families in CC BY paper excerpts."""

import argparse
import json

from decon_variants import reference_rows
from p1_grounded_chat import research_papers
from p1_specialized import REFERENCES, ROOT, admit
from rigging.filesystem.storage_path import StoragePath

SPECS = {
    "gpqa-diamond": (
        "Write a graduate-level science question grounded in the paper excerpt. Use four options and exactly one "
        "correct uppercase-letter response. Include plausible distractors with independently checkable rationales."
    ),
    "physics-verified": (
        "Write a multipart physics calculation grounded in the excerpt. Define every variable and unit. Validate "
        "the references using symbolic or independent numeric calculations. Use a checklist for partial credit."
    ),
    "frontierscience-olympiad": (
        "Write a self-contained olympiad-style calculation from the source result. Include enough information to "
        "derive one expression or number, an executable calculation, and a Verifyit math or numeric grader."
    ),
    "supergpqa-2500": (
        "Write a challenging science or applied mathematics MCQ grounded in the paper and its category. "
        "Supply at most ten choices, exactly one correct answer, and use Verifyit MCQ."
    ),
}
SUBJECTS = {
    "gpqa-diamond": "physics:cond-mat",
    "physics-verified": "physics:physics",
    "frontierscience-olympiad": "physics:astro-ph",
    "supergpqa-2500": "physics:astro-ph:IM",
}


def records_for(name):
    prior = ROOT / "p1/chat-supplement-v1/frontierscience-research"
    exclusion = set()
    for row in json.loads((prior / "sample.json").read_text())["sample"]:
        resource = StoragePath(row["proposal"].removesuffix(".proposal.json") + ".resources/seed/paper.json")
        source = json.loads(resource.read_text())
        exclusion.add(source["arxiv"].rsplit("/", 1)[-1].split("v")[0])
    manifest = json.loads((REFERENCES / "_manifest.json").read_text())
    references = [
        row["text"].casefold()
        for entry in manifest["benchmarks"]
        if entry["name"].startswith((name, "frontierscience-"))
        for row in reference_rows(REFERENCES, entry)
    ]
    for arxiv, doi, authors, title, excerpt, _ in research_papers(
        limit=75,
        subject=SUBJECTS[name],
        exclude=exclusion,
    ):
        if any(arxiv in row or doi.casefold() in row or title.casefold() in row for row in references):
            continue
        yield {
            "ref": f"https://doi.org/{doi}",
            "arxiv": f"https://arxiv.org/abs/{arxiv}",
            "copyright": "CC-BY",
            "credit": authors,
            "title": title,
            "excerpt": excerpt,
            "category": SUBJECTS[name],
            "screen": f"{title}\n{excerpt}",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(SPECS))
    args = parser.parse_args()
    admit(args.family, records_for(args.family), SPECS[args.family])


if __name__ == "__main__":
    main()
