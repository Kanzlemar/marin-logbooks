# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Move admitted research proposal references under their family identity."""

import json

from rigging.filesystem.storage_path import StoragePath
from taskforge.proposal import parse

SOURCE = StoragePath("s3://marin-us-east-02a/marin/users/benfeuer/taskforge-188/p1/chat-supplement-v1")
DESTINATION = SOURCE / "frontierscience-research"


def main():
    manifest = json.loads((SOURCE / "sample.json").read_text())
    published = []
    for row in manifest["sample"]:
        source = StoragePath(row["proposal"])
        proposal = source.read_text()
        if not parse(proposal).header.id.startswith("frontierscience-research/"):
            raise ValueError(f"Wrong family in research manifest: {source}")
        target = DESTINATION / source.name
        target.write_text(proposal)
        resource = source.name.removesuffix(".proposal.json") + ".resources/seed/paper.json"
        (DESTINATION / resource).write_text((SOURCE / resource).read_text())
        published.append({**row, "proposal": str(target)})
    (DESTINATION / "sample.json").write_text(json.dumps({"sample": published}))
    print("P1_RESEARCH_MANIFEST", len(published), flush=True)


if __name__ == "__main__":
    main()
