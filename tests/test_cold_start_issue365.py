"""Issue 365: an operator-selected prompt is the first inference after restart."""

import asyncio

import pytest

from giraffe import runner, states
from giraffe.models import RunConfig
from tests.fake_endpoint import FakeEndpoint


@pytest.mark.realtime(reason="exercises the actual HTTP client against a loopback server")
def test_selected_prompt_is_first_real_http_inference_after_restart():
    with FakeEndpoint() as endpoint:
        config = RunConfig(
            targets=[{
                "name": "local", "url": endpoint.url, "model": "fake-model",
                "restart_command": ["/usr/bin/true"],
            }],
            checks=["access"], stream=False, restart_target="local",
            cold_start={"prompt": {
                "fixture_id": "operator-question",
                "messages": [{"role": "system", "content": "Answer briefly."},
                             {"role": "user", "content": "What color is the sky?"}],
                "max_tokens": 17,
                "options": {"temperature": 0},
            }},
        )
        report = asyncio.run(runner.run_suite(config))

    assert len(endpoint.requests) == 1
    request = endpoint.requests[0]
    assert request["messages"] == [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "What color is the sky?"},
    ]
    assert request["max_tokens"] == 17 and request["temperature"] == 0
    assert request["stream"] is False

    record = report.requests[0]
    assert record.scenario == states.SETUP_PROBE_COLD_START
    assert record.fixture_id == "operator-question"
    restart = report.observations["targets"]["local"]["restart"]
    assert restart["status"] == states.RESTART_READY
    assert restart["selected_prompt"] == {"fixture_id": "operator-question", "max_attempts": 1}
    assert restart["inference_attempts"][0] == {
        "attempt": 1, "retry": False, "request_id": record.id, "status": "ok",
        "http_status": 200, "first_answer_ms": record.first_output_ms,
        "completion_ms": record.elapsed_ms,
    }
