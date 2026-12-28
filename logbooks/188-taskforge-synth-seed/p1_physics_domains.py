# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Map arXiv primary subjects to the six published PHYSICS-Verified domains."""

import argparse
import json
from collections import Counter

from rigging.filesystem.storage_path import StoragePath

BENCHMARK_SCOPE = "https://huggingface.co/datasets/yale-nlp/physics-verified#contents"
DOMAINS = {
    "atomic physics": {"physics.atom-ph", "physics.atm-clus", "cond-mat.quant-gas"},
    "classical mechanics": {"physics.class-ph", "physics.flu-dyn", "nlin.CD", "nlin.PS", "nlin.SI"},
    "electromagnetism": {"physics.acc-ph", "physics.app-ph", "physics.plasm-ph"},
    "optics": {"physics.optics"},
    "quantum mechanics": {"quant-ph", "cond-mat.mes-hall", "cond-mat.str-el", "cond-mat.supr-con"},
    "thermodynamics and statistical mechanics": {"cond-mat.stat-mech", "cond-mat.soft", "cond-mat.dis-nn"},
}
PRIMARY_DOMAIN = {subject: domain for domain, subjects in DOMAINS.items() for subject in subjects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capacity", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    capacity = json.loads((args.capacity / "capacity.json").read_text())
    sample = json.loads((args.capacity / "sample.json").read_text())
    counts = Counter()
    for subject, count in capacity["categories"].items():
        if domain := PRIMARY_DOMAIN.get(subject):
            counts[domain] += count
    candidates = Counter(
        PRIMARY_DOMAIN[row["primary_category"]]
        for row in sample
        if row["primary_category"] in PRIMARY_DOMAIN
    )
    projected = {
        "benchmark_scope": BENCHMARK_SCOPE,
        "capacity_receipt": str(args.capacity / "capacity.json"),
        "distinct_scoped_physics_sources": sum(counts.values()),
        "scoped_physics_sources_by_domain": dict(counts),
        "scoped_sample_by_domain": dict(candidates),
        "arxiv_subject_to_domain": PRIMARY_DOMAIN,
    }
    args.output.write_text(json.dumps(projected, sort_keys=True))
    print("P1_PHYSICS_DOMAIN_CAPACITY", sum(counts.values()), json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
