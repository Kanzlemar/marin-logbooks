# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import compact_general, gsm_transfer, trace_eval
from experiments.post_training.capabilities172 import transfer_client as client


def test_demonstrations_keep_grading_blind_and_preserve_the_question():
    case = gsm_transfer.GsmCase("row", 12, "What is 1234 + 4444?", "5678")
    plain = compact_general.panel([case], [], "plain")
    worked = trace_eval.prompted(plain, "worked")
    request = client._request(worked.tasks[0], client.Binding.released_base(), worked.budget)
    assert "5678" not in str(request)
    system, question = request["messages"]
    assert system["role"] == "system"
    assert question == {"role": "user", "content": case.question}
    assert request["chat_template_kwargs"]["enable_thinking"]
    assert request["max_tokens"] == plain.budget.max_completion_tokens
    assert len(plain.tasks[0].messages) == 1
