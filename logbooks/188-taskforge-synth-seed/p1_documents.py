# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generate P1 document-reasoning proposals from pinned CC BY-SA article excerpts."""

import argparse
import hashlib

from p1_grounded_chat import wiki_query
from p1_specialized import admit

CATEGORIES = {
    "facts-grounding-v2": (
        "Lighthouses in Scotland",
        "Lighthouses in England",
        "Lighthouses in Canada",
        "World Heritage Sites in Mexico",
        "National parks of New Zealand",
        "National parks of Norway",
        "National parks of Spain",
        "National parks of France",
    ),
    "longbench-v2": (
        "World Heritage Sites in Italy",
        "World Heritage Sites in Germany",
        "World Heritage Sites in France",
        "World Heritage Sites in Sweden",
        "World Heritage Sites in Greece",
        "World Heritage Sites in Japan",
        "Archaeological sites in Scotland",
        "Railway stations in England",
    ),
}
INSTRUCTIONS = {
    "facts-grounding-v2": (
        "Use the pinned document as the only factual basis. Ask for a substantive multi-part synthesis tied to "
        "specific evidence. Put the document in the JudgeSpec context and verify every expected claim against it. "
        "Distinguish a fully supported answer from one containing a single unsupported claim."
    ),
    "longbench-v2": (
        "Provide the supplied document and one original multiple-choice reasoning question. Use four choices and "
        "exact uppercase-letter scoring. Require linking evidence across distinct paragraphs. Quote the decisive "
        "spans in private gradability evidence and check that distractors contradict or misread them."
    ),
}


def category_documents(name):
    seen = set()
    content = set()
    emitted = 0
    for category in CATEGORIES[name]:
        fields = {
            "list": "categorymembers",
            "cmtitle": "Category:" + category,
            "cmnamespace": "0",
            "cmlimit": "500",
        }
        rows = wiki_query(fields)["query"]["categorymembers"]
        for row in rows:
            identity = row["pageid"]
            if identity in seen:
                continue
            seen.add(identity)
            response = wiki_query({"pageids": identity, "prop": "extracts|info", "explaintext": "1", "exlimit": "1"})
            article = response["query"]["pages"][0]
            paragraphs = [part.strip() for part in article.get("extract", "").split("\n") if len(part.strip()) > 100]
            if len(paragraphs) < 5:
                continue
            document = "\n\n".join(paragraphs[:20])[:18_000]
            if len(document) < (4_000 if name == "longbench-v2" else 2_000):
                continue
            fingerprint = hashlib.sha256(document.encode()).hexdigest()
            if fingerprint in content:
                continue
            content.add(fingerprint)
            yield {
                "ref": f"https://en.wikipedia.org/w/index.php?oldid={article['lastrevid']}",
                "title": article["title"],
                "license": "CC-BY-SA-4.0",
                "credit": "Wikipedia contributors",
                "document": document,
                "screen": document,
            }
            emitted += 1
            if emitted >= 65:
                return
        print("P1_DOCUMENT_PROGRESS", name, category, emitted, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(CATEGORIES))
    args = parser.parse_args()
    admit(args.family, category_documents(args.family), INSTRUCTIONS[args.family])


if __name__ == "__main__":
    main()
