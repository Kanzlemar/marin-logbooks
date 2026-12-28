# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from chat_proposals import chat_proposal
from decon_variants import reference_rows, scan
from families import CHAT_FAMILIES
from rigging.filesystem.storage_path import StoragePath
from taskforge.content_hash import digest
from taskforge.proposal import Grounding, parse, render

ACCESSION = "NC_000932.1"
REFSEQ = f"https://www.ncbi.nlm.nih.gov/nuccore/{ACCESSION}"
FASTA = (
    (ACCESSION, f"https://www.ncbi.nlm.nih.gov/sviewer/viewer.fcgi?id={ACCESSION}&db=nuccore&report=fasta&retmode=text"),
    ("AP000423.1", "https://www.ebi.ac.uk/ena/browser/api/fasta/AP000423.1"),
)
DNA = re.compile(r"[ACGTN]{30,}")
COMPLEMENT = str.maketrans("ACGT", "TGCA")


def read_reference(fasta_file):
    if fasta_file is not None:
        lines = fasta_file.read_text(encoding="ascii").splitlines()
        sequence = "".join(lines[1:])
        if not lines or lines[0].split()[0] != f">{ACCESSION}" or not re.fullmatch("[ACGTN]{154478}", sequence):
            raise ValueError("Staged FASTA is not the expected reference")
        return sequence, FASTA[0][1]
    for accession, endpoint in FASTA:
        try:
            with urlopen(endpoint) as reader:
                lines = reader.read(200_000).decode("ascii").splitlines()
        except URLError:
            continue
        sequence = "".join(lines[1:])
        if lines and accession in lines[0].split()[0] and re.fullmatch("[ACGTN]{154478}", sequence):
            return sequence, endpoint
    raise ValueError("Unable to read the pinned Arabidopsis RefSeq sequence")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--fasta-file", type=Path)
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()
    root, references = StoragePath(args.output), StoragePath(args.references)
    sequence, mirror = read_reference(args.fasta_file)
    sequence_sha256 = hashlib.sha256(sequence.encode()).hexdigest()
    family = next(family for family in CHAT_FAMILIES if family.name == "genomeqa")
    manifest = json.loads((references / "_manifest.json").read_text())
    heldout = [
        row["text"]
        for entry in manifest["benchmarks"]
        if entry["name"].startswith(family.name)
        for row in reference_rows(references, entry)
    ]
    if not heldout:
        raise ValueError("GenomeQA reference rows are missing")
    excluded = {
        line[index : index + 30]
        for text in heldout
        for line in DNA.findall(text.upper())
        for index in range(len(line) - 29)
    }
    candidates, seeds = [], []
    offsets = range(1000, len(sequence) - 64, 7321) if args.count == 5 else range(1200, len(sequence) - 64, 1201)
    for offset in offsets:
        window = sequence[offset : offset + 64]
        reverse = window.translate(COMPLEMENT)[::-1]
        if "N" in window or any(
            orientation[index : index + 30] in excluded for orientation in (window, reverse) for index in range(35)
        ):
            continue
        rank = len(candidates) + (1 if args.count == 5 else 101)
        variant = (rank - 1) % 5
        clause = ("first half", "second half", "full window", "positions 9 through 40", "positions 17 through 48")[
            variant
        ]
        portion = (window[:32], window[32:], window, window[8:40], window[16:48])[variant]
        count = sum(base in "GC" for base in portion)
        options = sorted({count, count + 1, count + 2, count + 3})
        options = options[rank % 4 :] + options[: rank % 4]
        provenance = {
            "reference": REFSEQ,
            "fasta_source": mirror,
            "accession": ACCESSION,
            "sequence_sha256": sequence_sha256,
            "region": [offset + 1, offset + 64],
            "window": window,
            "range": clause,
            "choices": options,
            "answer": "ABCD"[options.index(count)],
        }
        original = chat_proposal(family, rank)
        header = replace(
            original.header,
            source=replace(original.header.source, ref=REFSEQ, hash=digest(provenance)),
            resources=("seed/window.json",),
            grounding=Grounding.GROUNDED,
            null_reason=None,
        )
        body = (
            "## Task\n\nAsk the solver to count G and C in the specified range of a short plant reference window. "
            "Use the supplied window, choices and range.\n\n"
            "## Realism and workflow\n\nThe solver reads the displayed reference window in exact chat.\n\n"
            "## Research plan\n\nNone. The source accession, window and answer are in /seed/window.json.\n\n"
            "## Build plan\n\nExecute the reference count over the specified inclusive window "
            "and verify the answer letter.\n\n"
            "## Grader design and controls\n\nUse Verifyit MCQ and require the ANSWER: marker. "
            "Test the correct letter, a distractor and malformed text.\n\n"
            "## Risks and null conditions\n\nAbandon if the stated positions or multiple-choice answer are ambiguous."
        )
        document = render(replace(original, header=header, body=body))
        parse(document)
        path = root / f"slot-{rank:03d}.proposal.json"
        path.write_text(document)
        (root / f"slot-{rank:03d}.resources/seed/window.json").write_text(json.dumps(provenance))
        candidates.append({"rank": rank, "proposal": str(path)})
        seeds.append(
            {
                "id": header.id,
                "family": family.name,
                "repair": False,
                "repository": None,
                "text": f"Count G and C in the {clause} of this window: {window}",
            }
        )
        if len(candidates) == args.count:
            break
    (root / "seed-screen-input.json").write_text(json.dumps(seeds))
    classes = scan(str(root), str(references), device="cpu") if seeds else {"flagged_seed_ids": []}
    flagged = set(classes["flagged_seed_ids"])
    admitted = [row for row, seed in zip(candidates, seeds, strict=True) if seed["id"] not in flagged]
    if admitted:
        (root / "sample.json").write_text(json.dumps({"sample": admitted}))
    print("P0_GENOMEQA_ADMISSION", json.dumps({"checked": len(seeds), "admitted": len(admitted), "flags": len(flagged)}))


if __name__ == "__main__":
    main()
