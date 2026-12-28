# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit or audit the frozen December card families for M1-d."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import sleep

from fray.types import JobTags
from iris.client.client import iris_ctx
from iris.resources.state import JobState, is_job_finished
from iris.rpc import job_pb2
from marin.evaluation.model_config import load_model_config
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.evaluation.launch import launch_group
from experiments.evaluation.policy.identity import CheckoutState
from experiments.evaluation.policy.plan import BlockedInvalid, SubmitRun, plan_launch, prepare_model
from experiments.evaluation.policy.versions import POLICIES

REGION = "cw-rno2a"
RECORDS = "s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/m1-d-full-december"
CHECKPOINT = "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226/m1-d"
SECRETS = ("secret/tasks/users/me/evals",)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=tuple(POLICIES))
    parser.add_argument("commit")
    parser.add_argument("families", help="Comma-separated exact policy evaluation names")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()

    policy = POLICIES[args.policy]
    names = tuple(args.families.split(","))
    config = load_model_config(Path("experiments/post_training/snowball_arm_a_doom_rlvr_step40.yaml"))
    model = prepare_model(
        replace(
            config,
            name="sv02m-m1-d",
            location=CHECKPOINT,
            revision=None,
            tokenizer="open-athena/Marin-Snowball-67B-A2B-v0.2",
            tokenizer_revision="b6bec6aa5681a117ac511ed92538df652684c877",
        )
    )
    options = dict(
        baseline=False,
        checkout=CheckoutState(commit=args.commit, dirty_tree=None),
        evaluations=names,
        priority_band=job_pb2.PRIORITY_BAND_INTERACTIVE,
        federated_cluster=REGION,
        records_prefix=RECORDS,
        secret_refs=SECRETS,
        tags=JobTags(category="evaluation", gh_issue="marin-community/marin-logbooks#191"),
    )
    plan = plan_launch(policy, model, **options)
    for family, decision in plan.decisions.items():
        print(f"DECISION {family} {type(decision).__name__}", flush=True)
    if set(plan.decisions) != set(names):
        raise ValueError(f"Requested families were excluded: {plan.excluded}")
    if args.status:
        return
    invalid = tuple(decision.run.run_id for decision in plan.decisions.values() if isinstance(decision, BlockedInvalid))
    if invalid:
        plan = plan_launch(policy, model, rerun=invalid, **options)
    planned = {family for family, decision in plan.decisions.items() if isinstance(decision, SubmitRun)}
    assigned = {evaluation.identity.eval_ref.name for batch in plan.batches for evaluation in batch.evaluations}
    if planned != assigned or any(batch.accelerator.target_cluster != REGION for batch in plan.batches):
        raise ValueError("The policy plan does not match the selected families and region")

    client = iris_ctx().client
    jobs = {}
    for batch in plan.batches:
        group = launch_group(replace(batch, submission_cluster=REGION), client)
        jobs[str(group.job.job_id)] = group.job
        for evaluation in group.evaluations:
            print(f"EVAL_RUN {group.job.job_id} {evaluation.eval_name} {evaluation.run_id}", flush=True)
    failures = []
    while jobs:
        for name, job in tuple(jobs.items()):
            state = job.state_only()
            if is_job_finished(state):
                del jobs[name]
                print(f"EVAL_GROUP {name} {state}", flush=True)
                if state != JobState.SUCCEEDED:
                    failures.append(name)
        if jobs:
            sleep(30)
    if failures:
        raise RuntimeError(f"Evaluation groups failed: {failures}")


if __name__ == "__main__":
    main()
