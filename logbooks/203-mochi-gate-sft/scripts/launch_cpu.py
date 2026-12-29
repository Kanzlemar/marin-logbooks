# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Submit an in-region CPU analysis job on cw-us-east-08a at BATCH priority."""

from __future__ import annotations

import argparse
from pathlib import Path

from iris.cli.connect import IRIS_CLUSTER_CONFIG_DIRS, open_iris_client
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import job_pb2
from rigging.config_discovery import find_project_root, resolve_cluster_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit a cw-us-east-08a CPU job under gatesft-.")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--script", required=True, help="Relative path inside repo, e.g. logbooks/203-mochi-gate-sft/scripts/probe_lineage_weights.py")
    parser.add_argument("--description", required=True)
    parser.add_argument("--cpu", type=int, default=16)
    parser.add_argument("--memory", default="64GB")
    parser.add_argument("--disk", default="100GB")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if not args.job_name.startswith("gatesft-"):
        raise ValueError(f"Job name must start with gatesft-, got {args.job_name!r}")

    workspace = find_project_root(Path(__file__).resolve())
    assert workspace is not None, "Could not locate Marin project root"

    cluster_cfg_path = resolve_cluster_config("marin", dirs=IRIS_CLUSTER_CONFIG_DIRS)
    extra = [a for a in args.script_args if a != "--"]
    cmd = ["python", f"/app/{args.script.lstrip('/')}", *extra]

    resources = ResourceSpec(cpu=args.cpu, memory=args.memory, disk=args.disk)
    constraints = [
        Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-us-east-08a"),
    ]

    print(f"Submitting {args.job_name} -> cw-us-east-08a CPU ({args.cpu}c, {args.memory}, BATCH)", flush=True)
    with open_iris_client(
        config_file=cluster_cfg_path,
        workspace=workspace,
        extra_bundle_includes=("logbooks/203-mochi-gate-sft/**",),
    ) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_command(*cmd),
            name=args.job_name,
            resources=resources,
            environment=EnvironmentSpec(
                env_vars={"PYTHONUNBUFFERED": "1"},
            ),
            constraints=constraints,
            replicas=1,
            max_retries_failure=0,
            max_retries_preemption=2,
            priority_band=job_pb2.PRIORITY_BAND_BATCH,
            timeout=None,
            tags=job_pb2.JobTags(
                category="development",
                gh_issue="https://github.com/marin-community/marin-logbooks/issues/203",
            ),
            description=args.description,
        )
        print(f"JOB_ID={job.job_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
