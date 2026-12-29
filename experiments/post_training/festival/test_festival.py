# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check app semantics, isolation, and the split boundary without a language artifact."""

import asyncio
import json
from dataclasses import replace

import pytest
from rolloutengine.harness.festival.attendance import Rejected
from rolloutengine.harness.festival.runtime import FestivalSession
from rolloutengine.harness.workspaces import WorkspaceSession
from rolloutengine.models import TraceMode
from rolloutengine.test_support import ReplayModel, arithmetic_task, tool_call, tool_observations
from taskcompendium.models import TextMessage

from .corpus import UNSEEN, UNSEEN_RULES, Goal, Split, Workflow, engine, rollout, transfer_task, workflows
from .panel import compare, evaluate
from .reference import Coverage, service
from .transfer import TransferPolicy, Trial, cases
from .validate import Control, Policy, validate_transfer


def test_capacity_limit_partial_supply_and_unrelated_groups():
    task = Workflow(
        Goal("classes", "enroll_teams"), (Goal("press", "cut_badges"), Goal("merch", "assemble_bags")), Coverage.GAP
    )
    initial = task.initial()
    east = initial.attendance["classes"]["East"]
    east.update(headcount=41, free_seats=11, team_size=4, teams_waiting=8)
    press = initial.services["press"]
    press.update(paper_stock=31, badges_per_sheet=8)
    session = FestivalSession(initial.model_copy(deep=True))
    assert session.transact("enroll_teams", {"group": "East", "teams": 2}) == dict(
        east, headcount=49, free_seats=3, teams_waiting=6
    )
    assert session.transact("cut_badges", {"sheets": 5}) == dict(press, badges=40, paper_stock=26)
    assert session.transact("inspect_classes", {"group": "West"}) == initial.attendance["classes"]["West"]


def test_control_cannot_access_private_evidence_or_reuse_state():
    async def exercise():
        workflow = next(w for w in workflows() if w.update.action == "redeem_vouchers")
        # Use an existing test fixture as a transient prefix. This test exercises the
        # model interface without creating or retaining training prompts.
        prefix = arithmetic_task().context.events[0]
        assert isinstance(prefix, TextMessage)
        keys = ("scope", workflow.rule_key, *workflow.signature)
        task = workflow.task(dict.fromkeys(keys, prefix.content))
        spec = rollout(task, TraceMode.MESSAGES)
        runtime = engine()
        reference, noop = await asyncio.gather(
            *(runtime.run_task(spec, Policy(workflow, control)) for control in (Control.REFERENCE, Control.NOOP))
        )
        assert reference.grade.reward == 1
        assert noop.grade.reward == 0
        model = ReplayModel(
            [
                tool_call("snapshot", {}, call_id="read"),
                tool_call("inspect_tickets", {"group": "East", "path": "grader"}, call_id="extra"),
                tool_call("redeem_vouchers", {"group": "East", "vouchers": True}, call_id="bool"),
                tool_call("inspect_tickets", {"group": "East"}, call_id="public"),
                {"role": "assistant", "content": task.grader.model_dump_json()},
            ]
        )
        result = await runtime.run_task(spec, model.complete)
        assert result.grade.reward == 0
        *errors, public = tool_observations(result)
        assert all(set(item) == {"error"} for item in errors)
        assert public == workflow.initial().attendance["tickets"]["East"]
        for request in model.requests:
            assert request.messages[0] == {"role": "user", "content": " ".join([prefix.content] * len(keys))}
            assert set(request.options) == {"tools"}
            names = {tool["function"]["name"] for tool in request.options["tools"]}
            assert names == {tool.name for tool in task.interaction_tools}
            visible = json.dumps([request.options, request.messages])
            assert all(field not in visible for field in ("structured_exact", "initial_state", task.id, "service_a"))

    asyncio.run(exercise())


def test_population_disjoint_actions_and_no_holdout_tools_in_training():
    seen = set()
    decisions = set()
    for flow in workflows():
        assert flow.signature not in seen
        seen.add(flow.signature)
        assert flow.decision not in decisions
        decisions.add(flow.decision)
        if flow.split == Split.TRAIN:
            state = flow.initial()
            assert UNSEEN.isdisjoint((*state.services, *state.attendance))
            assert flow.coverage not in UNSEEN_RULES
    assert len(decisions) >= 5000


def test_spare_capacity_changes_downstream_order():
    workflow = Workflow(
        Goal("hotel", "check_out"),
        (Goal("transit", "charter_coaches"), Goal("kitchen", "pack_lunches")),
        Coverage.CASCADE,
    )
    initial = workflow.initial()
    initial.attendance["hotel"]["East"].update(headcount=39, scheduled_departures=2)
    initial.attendance["hotel"]["West"].update(headcount=80, scheduled_departures=6)
    initial.services["transit"].update(coach_seats=28, coach_cost=180, minibus_seats=14, minibus_cost=90)
    expected = workflow.expected(initial)
    assert expected.services["transit"]["minibuses"] == 0
    assert expected.services["transit"]["chartered_seats"] == 112
    assert expected.services["kitchen"]["packed"] == 112
    assert initial.services["kitchen"]["lunch_stock"] - expected.services["kitchen"]["lunch_stock"] == 112
    assert initial.attendance["hotel"]["West"]["headcount"] == 80


def test_equivalent_calculations_across_different_apps():
    a = Workflow(
        Goal("hotel", "check_out"), (Goal("audio", "charge_cases"), Goal("press", "print_guides")), Coverage.LARGER
    )
    b = Workflow(
        Goal("classes", "drop_enrollments"),
        (Goal("audio", "pair_headsets"), Goal("kitchen", "bake_trays")),
        Coverage.LARGER,
    )
    assert a.split == Split.TRAIN and b.split == Split.APPLICATION
    assert a.signature != b.signature
    assert a.decision == b.decision


def test_charter_can_choose_a_mixed_fleet_or_only_minibuses():
    record = dict(coach_seats=27, coach_cost=130, minibus_seats=10, minibus_cost=55)
    assert service("charter_coaches", 35, record).arguments == dict(coaches=1, minibuses=1)
    assert service("charter_coaches", 18, record).arguments == dict(coaches=0, minibuses=2)


def test_ineligible_refund_is_atomic_and_fee_is_per_ticket():
    workflow = next(w for w in workflows() if w.update.action == "refund_tickets")
    session = FestivalSession(workflow.initial())
    east = session.state.attendance["tickets"]["East"]
    east.update(pending_returns=7, returns_on_hold=2, price_cents=1100, fee_cents=85)
    before = east.copy()
    with pytest.raises(Rejected, match="not_eligible"):
        session.transact("refund_tickets", {"group": "East", "tickets": 7, "refund_cents": 7105})
    with pytest.raises(Rejected, match="incorrect_refund"):
        session.transact("refund_tickets", {"group": "East", "tickets": 5, "refund_cents": 5415})
    assert session.transact("inspect_tickets", {"group": "East"}) == before
    refund = session.transact("refund_tickets", {"group": "East", "tickets": 5, "refund_cents": 5075})
    assert refund == dict(before, headcount=before["headcount"] - 5, pending_returns=2, refunded_cents=5075)


def test_transfer_references_and_valid_near_misses():
    prefix = arithmetic_task().context.events[0]
    assert isinstance(prefix, TextMessage)
    asyncio.run(validate_transfer({case.key: prefix.content for case in cases()}))


@pytest.mark.parametrize(
    "kind,action,fields,reason",
    [
        ("board", "add_prerequisite", {"card": "Map", "prerequisite": "Print"}, "cycle"),
        ("board", "start", {"card": "Review"}, "cannot_start"),
        ("library", "renew", {"title": "Atlas"}, "cannot_renew"),
        ("playlist", "move_before", {"track": "End", "before": "missing"}, "invalid_move"),
        ("playlist", "set_fade_out", {"track": "Intro", "seconds": 15}, "invalid_duration"),
        ("playlist", "set_favorite", {"track": "Cedar", "favorite": 0}, "invalid_arguments"),
        ("playlist", "inspect_playlist", {"path": "grader"}, "invalid_arguments"),
        ("library", "snapshot", {}, "unknown_tool"),
    ],
)
def test_workspace_rejection_preserves_all_records(kind, action, fields, reason):
    state = next(case.initial for case in cases() if case.initial.kind == kind)
    session = WorkspaceSession(state.model_copy(deep=True))
    result = asyncio.run(session.call(action, fields))
    assert json.loads(result.content) == {"error": reason}
    assert session.state == state


def test_checkpoint_comparison_pairs_complete_cases_and_rejects_fixture_drift():
    prefix = arithmetic_task().context.events[0]
    assert isinstance(prefix, TextMessage)
    tasks = list(cases())[:3]
    groups = {"library": [transfer_task(case, prefix.content) for case in tasks]}

    async def run(trials):
        results = []
        for task, case, trial in zip(groups["library"], tasks, trials, strict=True):
            policy = TransferPolicy(case.key, trial)
            results.extend([row async for row in evaluate({"library": [task]}, policy)])
        return results

    baseline = asyncio.run(run([Trial.REFERENCE, Trial.WRONG, Trial.PARTIAL]))
    candidate = asyncio.run(run([Trial.WRONG, Trial.REFERENCE, Trial.REFERENCE]))
    score = compare(groups, baseline, reversed(candidate))["library"]
    assert (score.baseline_passes, score.candidate_passes, score.gains, score.regressions) == (1, 2, 2, 1)
    assert score.delta == 1 / 3
    with pytest.raises(ValueError, match="Missing results"):
        compare(groups, baseline[:-1], candidate)
    with pytest.raises(ValueError, match="repeated"):
        compare(groups, baseline, [*candidate, candidate[0]])
    # Same task ID and prompt, different starting borrower. This cannot be a paired trial.
    changed = tasks[0].initial.model_copy(deep=True)
    changed.books["Atlas"].borrower = "Bo"
    groups["library"][0] = transfer_task(replace(tasks[0], initial=changed), prefix.content)
    with pytest.raises(ValueError, match="changed case"):
        compare(groups, baseline, candidate)
