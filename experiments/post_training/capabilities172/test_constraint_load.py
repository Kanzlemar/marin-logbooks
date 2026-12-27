# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict

from experiments.post_training.capabilities172 import constraint_load as load


def test_history_and_state_answers_follow_the_visible_edits_and_inventory():
    # Replay each short conversation from the model's side, without the operation or variant labels.
    panel = load.trials()
    matched = {(t.case, t.variant, t.count, t.mode): t for t in panel if t.gap == "short" and t.turns == 4}
    for (case, variant, count, mode), trial in matched.items():
        if mode != "history":
            continue
        query = trial.task.messages[-1]["content"]
        inventory = {}
        for line in query.splitlines()[1:-1]:
            service, *offers = line.split(" | ")
            inventory[service] = dict(offer.split() for offer in offers)
        codes = [code for offers in inventory.values() for code in offers.values()]
        assert len(set(codes)) == 32 and "00" not in codes

        selected = {}
        original = {}
        fare = ""
        for message in trial.task.messages[:-1:2]:
            for line in message["content"].splitlines():
                match line.rstrip(".").split():
                    case ["My", "fare", "is", color]:
                        fare = color
                    case ["Book", service, "=", value]:
                        original[service] = selected[service] = value
                    case ["Skip", service, "=", _]:
                        selected[service] = "none"
                    case ["Switch", service, *_]:
                        (other,) = inventory[service].keys() - {selected[service]}
                        selected[service] = other
                    case ["I", "withdraw", "the", "switch", "for", name, *_]:
                        service = name.rstrip(".")
                        selected[service] = original[service]
                    case ["Change", service, "to", value, rule, "on", "the", color, "fare"]:
                        if (rule == "only") == (color == fare):
                            selected[service] = value

        assert len(original) == count
        assert set(selected) == set(inventory)
        names = ",".join(selected[key] for key in inventory)
        booking = ", ".join(offers.get(selected[key], "00") for key, offers in inventory.items())
        state = matched[case, variant, count, "state"]
        oracle = matched[case, variant, count, "oracle"]
        assert trial.task.messages[:-1] == state.task.messages[:-1] == oracle.task.messages[:-1]
        assert load.score(state, names)
        assert load.score(trial, booking)
        assert load.score(oracle, booking)
        summary = oracle.task.messages[-1]["content"].removesuffix(query)
        assert dict(line.split(" = ") for line in summary.splitlines()[1:]) == selected


def test_counterfactuals_require_one_changed_answer_and_reject_incomplete_lists():
    pairs = defaultdict(dict)
    for t in load.trials():
        pairs[t.case, t.count, t.turns, t.gap, t.mode][t.variant] = t
    for pair in pairs.values():
        a, b = pair[0], pair[1]
        assert a.task.messages[0] != b.task.messages[0]
        if a.mode != "oracle":
            assert a.task.messages[1:] == b.task.messages[1:]
        assert a.target == b.foil and b.target == a.foil
        assert sum(x != y for x, y in zip(a.target.split(","), b.target.split(","), strict=True)) == 1
        assert not load.score(a, b.target)
        assert not load.score(a, a.target.rsplit(",", 1)[0])
        assert not load.score(a, a.target + ",00")


def test_turn_and_distance_controls_preserve_instructions_and_answers():
    groups = defaultdict(dict)
    for trial in load.trials():
        if trial.mode in ("flat", "history"):
            groups[trial.case, trial.variant, trial.count][trial.turns, trial.gap] = trial
    for group in groups.values():
        flat = group[1, "short"].task.messages[0]["content"]
        assert len({trial.target for trial in group.values()}) == 1
        for (turns, gap), trial in group.items():
            user = [m["content"] for m in trial.task.messages if m["role"] == "user"]
            assert len(user) == turns
            if gap == "short":
                assert "\n".join(user) == flat
        if (4, "near") in group:
            near, far = (group[4, gap].task.messages for gap in ("near", "far"))
            assert near[1:] == far[1:]
            first, second = (chat[0]["content"].splitlines() for chat in (near, far))
            assert sorted(first) == sorted(second)
            opening = group[4, "short"].task.messages[0]["content"].splitlines()[1]
            assert first.index(opening) > second.index(opening)
