# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build science tasks from a stratified selection of qualified paper records."""

import argparse

from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit
from rigging.filesystem.storage_path import StoragePath

SPECS = {
    "gpqa-diamond": (
        "Write a graduate-level science question that requires a new inference from the supplied paper's topic. "
        "Include credible alternatives with independently checkable rationales. Do not reproduce a source sentence "
        "as an option. Honor the prescribed answer position and make option lengths comparable."
    ),
    "physics-verified": (
        "Write a multipart physics problem using the supplied paper's method or result. Assign one named field to "
        "each answer and state its required units and formatting. Validate the canonical response independently. "
        "Grade the corresponding submitted field under its own tolerance or physical rubric. Never search the whole "
        "reply for a possible target number. A response that supplies a list of guesses must earn zero."
    ),
    "frontierscience-olympiad": (
        "Write a competition-level calculation that requires a derivation or nontrivial combination of constraints. "
        "Specify the final answer's precision, representation and units. The private worked solution and positive "
        "check must use that exact answer format. Test the grader on a wrong value and a malformed reply."
    ),
    "supergpqa-2500": (
        "Write a hard scientific or applied mathematics question that requires combining evidence or applying a "
        "principle. Avoid a trivial calculation or an option that repeats the excerpt. Supply independently "
        "plausible alternatives of comparable length and honor the prescribed key position."
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=tuple(SPECS))
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    args = parser.parse_args()
    rows = qualified_seed_rows(args.seed_manifest, args.family)
    records = ({**authoring_record(row), "excerpt": row["text"]} for row in rows)
    admit(args.family, records, SPECS[args.family], output=REPAIR_OUTPUT)


if __name__ == "__main__":
    main()
