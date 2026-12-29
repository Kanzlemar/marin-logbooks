# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Submit lineage teacher-forced Megatron forward pass to cw-us-east-08a GB200 at BATCH priority."""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from uuid import uuid4

from iris.cli.connect import IRIS_CLUSTER_CONFIG_DIRS, open_iris_client
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp, device_variant_constraint
from iris.cluster.platforms.k8s.coreweave_topology import gpu_gang_coscheduling_level
from iris.cluster.types import CoschedulingConfig, Entrypoint, EnvironmentSpec, ResourceSpec, gpu_device
from iris.rpc import job_pb2
from rigging.config_discovery import find_project_root, resolve_cluster_config

IRIS_TASK_IMAGE = (
    "ghcr.io/marin-community/iris-task@sha256:867a7158fbfa8d95ffe137bfb3b768f8557c51e7224d6f50db7c0df271b58b14"
)
DEFAULT_TRACES_S3 = "s3://marin-us-east-08a/marin/experiments/mochi-loop-interp/traces/v2/trace_set.jsonl.gz"
DEFAULT_OUT_BASE = "s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/activations"


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit lineage Megatron forward-pass job on 4x gb200-4x.")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--ckpt-label", required=True)
    parser.add_argument("--model-source-uri", required=True)
    parser.add_argument("--traces-s3", default=DEFAULT_TRACES_S3)
    parser.add_argument("--out-prefix", default=None)
    parser.add_argument("--replicas", type=int, default=4)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--max-traces", type=int, default=0)
    args = parser.parse_args()

    if not args.job_name.startswith("gatesft-"):
        raise ValueError(f"Job name must start with gatesft-, got {args.job_name!r}")

    out_prefix = args.out_prefix or f"{DEFAULT_OUT_BASE}/{args.ckpt_label}"
    workspace = find_project_root(Path(__file__).resolve())
    assert workspace is not None, "Could not locate Marin project root"

    cluster_cfg_path = resolve_cluster_config("marin", dirs=IRIS_CLUSTER_CONFIG_DIRS)
    rendezvous_uri = (
        f"s3://marin-us-east-08a/marin/experiments/mochi-gate-sft/rendezvous/"
        f"{args.job_name}-{uuid4().hex[:8]}.txt"
    )

    setup_cmd = shlex.join(("bash", "/app/vendor/skyrl/cloud/iris/setup_task_runtime.sh", "megatron-export"))
    run_cmd = [
        "bash",
        "-lc",
        (
            "source /app/vendor/skyrl/cloud/iris/load_runtime_environment.sh && "
            'load_runtime_environment "$(skyrl_task_runtime_file)" && '
            + shlex.join(
                [
                    "python",
                    "/app/logbooks/203-mochi-gate-sft/scripts/node_entry.py",
                    "--traces-s3",
                    args.traces_s3,
                    "--model-source-uri",
                    args.model_source_uri,
                    "--out-prefix",
                    out_prefix,
                    "--ckpt-label",
                    args.ckpt_label,
                    "--rendezvous-uri",
                    rendezvous_uri,
                    "--gpus-per-node",
                    str(args.gpus_per_node),
                    "--max-traces",
                    str(args.max_traces),
                ]
            )
        ),
    ]

    resources = ResourceSpec(cpu=64, memory="700GB", disk="1TB")
    resources.device = gpu_device("GB200", args.gpus_per_node)
    coscheduling = CoschedulingConfig(
        group_by=gpu_gang_coscheduling_level("GB200", args.gpus_per_node, args.replicas)
    )
    constraints = [
        Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-us-east-08a"),
        device_variant_constraint(["gb200"]),
    ]

    print(
        f"Submitting {args.job_name} ({args.ckpt_label}) -> cw-us-east-08a "
        f"({args.replicas}x GB200x{args.gpus_per_node}, coscheduling={coscheduling.group_by}, BATCH)\n"
        f"  model={args.model_source_uri}\n  out={out_prefix}",
        flush=True,
    )

    with open_iris_client(
        config_file=cluster_cfg_path,
        workspace=workspace,
        extra_bundle_includes=("logbooks/203-mochi-gate-sft/**",),
    ) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_command(*run_cmd),
            name=args.job_name,
            task_image=IRIS_TASK_IMAGE,
            resources=resources,
            environment=EnvironmentSpec(
                env_vars={
                    "PYTHONUNBUFFERED": "1",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                },
                extras=["gpu"],
                setup_scripts=[setup_cmd],
            ),
            constraints=constraints,
            coscheduling=coscheduling,
            replicas=args.replicas,
            max_retries_failure=0,
            max_retries_preemption=4,
            priority_band=job_pb2.PRIORITY_BAND_BATCH,
            timeout=None,
            tags=job_pb2.JobTags(
                category="development",
                gh_issue="https://github.com/marin-community/marin-logbooks/issues/203",
            ),
            description=(
                f"Mochi lineage teacher-forced forward pass ({args.ckpt_label}) on frozen #198 traces "
                "(16x GB200, TP1/EP16/BF16) measuring attn_gate and copy mass"
            ),
        )
        print(f"JOB_ID={job.job_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
