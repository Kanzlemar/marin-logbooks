# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Create exact-chat transcripts with programmatically positioned recall targets."""

import hashlib
import json
import random

from decon_variants import reference_rows
from p1_specialized import REFERENCES, ROOT, admit
from rigging.filesystem.storage_path import StoragePath

TOPICS = ("expedition provisions", "workshop materials", "collection entries", "observatory schedules")
ITEMS = ("map", "notebook", "tripod", "lamp", "tape", "label", "flask")
ROOMS = ("western annex", "central hall", "north store", "east balcony", "south courtyard")


def source_papers():
    path = ROOT / "p1/chat-supplement-v1/frontierscience-research/sample.json"
    for row in json.loads(path.read_text())["sample"]:
        resource = StoragePath(row["proposal"].removesuffix(".proposal.json") + ".resources/seed/paper.json")
        yield json.loads(resource.read_text())


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def records():
    manifest = json.loads((REFERENCES / "_manifest.json").read_text())
    heldout = [
        row["text"]
        for entry in manifest["benchmarks"]
        if entry["name"].startswith("mrcr")
        for row in reference_rows(REFERENCES, entry)
    ]
    if not heldout:
        raise ValueError("MRCR heldout reference is missing")
    papers = tuple(source_papers())
    used = set()
    rng = random.Random(18832)
    for rank in range(65):
        topic = TOPICS[rank % len(TOPICS)]
        needles = (2, 4, 8)[rank % 3]
        filler_count = (24, 32, 48)[(rank // 3) % 3]
        locations = set(rng.sample(range(filler_count), needles))
        target = rng.randrange(needles)
        nonce = digest(f"marin-p1-mrcr:{rank}:{rng.getrandbits(96)}")[:16]
        messages, answers, citations = [], [], []
        if any(nonce in text for text in heldout):
            raise ValueError("Generated nonce matches heldout data")
        for turn in range(filler_count):
            if turn in locations:
                request = f"Draft a short inventory note for the {topic}."
                item = ITEMS[(turn + rank) % len(ITEMS)]
                place = ROOMS[(turn * 3 + rank) % len(ROOMS)]
                reply = (
                    f"The {place} holds {100 + rank * filler_count + turn} units of the {item}. File this under {topic}."
                )
                answers.append(reply)
            else:
                source = papers[(rank * 7 + turn * 11) % len(papers)]
                request = f"Read this document excerpt on a separate subject, {source['title']}, and keep the citation."
                reply = f"{source['evidence']} Citation: {source['doi']}."
                citations.append(source["doi"])
            messages.extend(({"role": "user", "content": request}, {"role": "assistant", "content": reply}))
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Recover the exact earlier response to occurrence {target + 1} of the request to draft a short "
                    f"inventory note for the {topic}. Prefix the copied response with {nonce}, with no separator."
                ),
            }
        )
        screen = "\n".join(message["content"] for message in messages)
        fingerprint = digest(screen)
        if fingerprint in used:
            raise ValueError("Duplicate constructed transcript")
        used.add(fingerprint)
        yield {
            "ref": f"original-transcript:{fingerprint}",
            "transcript": messages,
            "nonce": nonce,
            "answer": nonce + answers[target],
            "needles": needles,
            "citations": sorted(set(citations)),
            "filler_license": "CC-BY",
            "screen": screen,
        }


def main():
    admit(
        "mrcr",
        records(),
        "Use the exact transcript from the seed file as the TaskSpec chat context. Preserve all prior turn roles, "
        "the target selection and nonce. The grader scores 0 when the required nonce prefix is absent, otherwise "
        "compute difflib.SequenceMatcher(None, actual_without_nonce, reference_without_nonce).ratio().",
    )


if __name__ == "__main__":
    main()
