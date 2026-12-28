# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the blinded bundle without displaying its tasks or unblinding key."""

import argparse
import json
from hashlib import sha256

from rigging.filesystem.storage_path import StoragePath

from p1_review_bundle import IDENTITY, SECRET

FORBIDDEN_KEYS = {
    "api_key",
    "access_token",
    "secret_key",
    "authorization",
    "password",
    "credentials",
    "teacher",
    "teacher_model",
    "author",
    "author_role",
    "author_model",
    "acceptance_status",
    "workpiece",
}


def nested_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key.lower().replace("-", "_")
            yield from nested_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from nested_keys(child)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=StoragePath)
    args = parser.parse_args()
    payload = (args.root / "review-bundle-v1.json").read_bytes()
    text = payload.decode()
    rows = json.loads(text)
    key = json.loads((args.root / "review-unblinding-key-v1.json").read_text())
    if len(rows) != len(key) or {row["blinded_id"] for row in rows} != key.keys():
        raise ValueError("Blinded ID coverage differs from the separate key")
    if SECRET.search(text) or IDENTITY.search(text) or set(nested_keys(rows)) & FORBIDDEN_KEYS:
        raise ValueError("Review bundle failed the blinding or credential screen")
    if any(not row["solver_prompt"] or not row["answer_format"] or not row["grader_summary"] for row in rows):
        raise ValueError("Incomplete review entry")
    print("P1_REVIEW_BUNDLE_VERIFIED", len(rows), len(payload), sha256(payload).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
