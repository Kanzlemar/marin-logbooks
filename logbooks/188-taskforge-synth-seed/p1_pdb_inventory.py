# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pin the released wwPDB structure inventory before geometry seed qualification."""

import argparse
import gzip
import json
from hashlib import sha256

import httpx
from rigging.filesystem.storage_path import StoragePath

INVENTORY = "https://files.wwpdb.org/pub/pdb/holdings/released_structures_last_modified_dates.json.gz"
LICENSE = "https://www.rcsb.org/pages/usage-policy"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=StoragePath)
    parser.add_argument("--source", default=INVENTORY)
    args = parser.parse_args()
    response = httpx.get(args.source, follow_redirects=True)
    response.raise_for_status()
    content = response.content
    snapshot = json.loads(gzip.decompress(content))
    if not isinstance(snapshot, dict) or not snapshot:
        raise ValueError("The released structure inventory must be keyed by structure ID")
    digest = sha256(content).hexdigest()
    prefix = args.output / digest
    (prefix / "source-inventory.json.gz").write_bytes(content)
    receipt = {
        "source": args.source,
        "last_modified": response.headers.get("Last-Modified"),
        "source_sha256": digest,
        "license": "cc0-1.0",
        "license_evidence": LICENSE,
        "released_structure_ids": len(snapshot),
        "scope": "raw_archive_inventory",
    }
    (prefix / "receipt.json").write_text(json.dumps(receipt, sort_keys=True))
    print("P1_PDB_INVENTORY", json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
