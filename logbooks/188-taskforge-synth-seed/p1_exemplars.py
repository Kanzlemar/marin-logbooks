# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attach only structural exemplar summaries to admitted synthesis proposals."""

import argparse
import json
import random
import re
import time
from dataclasses import replace

from decon_variants import reference_rows
from p1_specialized import OUTPUT, REFERENCES, ROOT
from rigging.filesystem.storage_path import StoragePath
from taskforge.content_hash import digest
from taskforge.proposal import parse, render

FORMATS = {
    "arc-agi-2": "training input/output grids, then a test grid and one JSON-grid answer",
    "facts-grounding-v2": "source document and question, then a supported answer",
    "frontierscience-olympiad": "self-contained calculation, then an expression or number",
    "mrcr": "alternating roles, then an earlier-response reference with a nonce",
    "longbench-v2": "source document and question with options, then one letter",
    "supergpqa-2500": "question with options, then the single correct option",
}


def record_shape(name, text):
    characters = len(text)
    bucket = 1 << (max(1, characters) - 1).bit_length()
    shape = {"format": FORMATS[name], "character_bucket_upper_bound": bucket}
    if name == "arc-agi-2":
        sizes = re.findall(r"\[\s*\[([0-9, ]+)\]", text)
        shape["grid_widths"] = sorted({len(row.split(",")) for row in sizes})
    elif name == "mrcr":
        turns = text.count('"role"') or len(re.findall(r"(?im)^ *(?:user|assistant|system):", text))
        if turns:
            shape["turn_bucket_upper_bound"] = 1 << (turns - 1).bit_length()
    elif name in ("longbench-v2", "supergpqa-2500"):
        options = len(re.findall(r"(?m)^\s*[A-J][.):]", text))
        if 2 <= options <= 10:
            shape["option_count"] = options
    return shape


def attach(name):
    catalog = json.loads((REFERENCES / "_manifest.json").read_text())
    rows = [
        (row["id"], record_shape(name, row["text"]))
        for entry in catalog["benchmarks"]
        if entry["name"].startswith(name)
        for row in reference_rows(REFERENCES, entry)
    ]
    if len(rows) < 3:
        raise ValueError(f"Need three structural reference shapes for {name}")
    randomizer = random.Random("188/exemplar/" + name)
    dest = ROOT / "p1/chat-final-v1" / name
    source = OUTPUT / name
    admitted = json.loads((source / "sample.json").read_text())["sample"]
    if len(admitted) != 50:
        raise ValueError(f"Expected a complete screened manifest for {name}")
    result, links = [], {}
    for row in admitted:
        path = StoragePath(row["proposal"])
        original = parse(path.read_text())
        selected = randomizer.sample(rows, 3)
        masked = [shape for _, shape in selected]
        links[original.header.id] = [identity for identity, _ in selected]
        header = replace(
            original.header,
            source=replace(original.header.source, hash=digest((original.header.source.hash, masked))),
            resources=(*original.header.resources, "seed/exemplars.json"),
        )
        body = original.body + (
            "\n\nUse /seed/exemplars.json for response structure only. "
            "The licensed or procedural evidence in /seed/evidence.json supplies all substantive content."
        )
        proposal = render(replace(original, header=header, body=body))
        parse(proposal)
        final = dest / path.name
        resources = path.name.removesuffix(".proposal.json") + ".resources"
        evidence = (source / resources / "seed/evidence.json").read_text()
        (dest / resources / "seed/evidence.json").write_text(evidence)
        (dest / resources / "seed/exemplars.json").write_text(json.dumps(masked, sort_keys=True))
        (dest / resources / "exemplar-ids.json").write_text(json.dumps(links[original.header.id]))
        final.write_text(proposal)
        result.append({**row, "proposal": str(final)})
    (dest / "exemplar-map.json").write_text(json.dumps(links, sort_keys=True))
    (dest / "sample.json").write_text(json.dumps({"sample": result}))
    print("P1_EXEMPLARS_READY", name, len(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("families", nargs="+", choices=tuple(FORMATS))
    parser.add_argument("--wait-for-manifests", action="store_true")
    args = parser.parse_args()
    pending = list(dict.fromkeys(args.families))
    while pending:
        ready = [name for name in pending if not args.wait_for_manifests or (OUTPUT / name / "sample.json").exists()]
        for name in ready:
            attach(name)
            pending.remove(name)
        if pending:
            time.sleep(45)


if __name__ == "__main__":
    main()
