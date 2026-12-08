from __future__ import annotations

import asyncio
from types import SimpleNamespace

from inspect_ai.model import BatchConfig, GenerateConfig
from openai._types import NOT_GIVEN
from openai.types.chat import ChatCompletion

from chattest.batch import OpenRouterBatcher, OpenRouterBatchInfo, _result_from_row, batch_payload
from chattest.catalog import JudgeSpec
from chattest.models import judge_model

CRITERIA = "### Test rubric\nPass when the answer is useful.\n"


def completion_body(text: str = "hello") -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "judge/model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    }


def request(model: str, custom_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        request={
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
            "extra_headers": {"X-Test": "1"},
            "extra_body": {"tools": [{"type": "openrouter:web_search"}]},
            "temperature": NOT_GIVEN,
        },
        custom_id=custom_id,
        headers={"X-Test": "1"},
    )


def test_batch_payload_merges_extra_body_and_strips_request_only_fields():
    payload = batch_payload([request("judge/model:batch", "a"), request("judge/model:batch", "b")])
    assert payload["endpoint"] == "/v1/chat/completions"
    assert payload["model"] == "judge/model"
    assert payload["completion_window"] == "24h"
    assert payload["requests"][0] == {
        "custom_id": "a",
        "body": {
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "openrouter:web_search"}],
        },
    }
    assert "extra_headers" not in payload["requests"][0]["body"]


def test_parses_successful_and_failed_batch_rows():
    parsed = _result_from_row({"custom_id": "a", "response": {"status_code": 200, "body": completion_body()}})
    assert isinstance(parsed, ChatCompletion)
    assert parsed.choices[0].message.content == "hello"
    failed = _result_from_row({"custom_id": "a", "error": {"message": "provider failed"}})
    assert isinstance(failed, Exception)
    assert "provider failed" in str(failed)


def test_ignores_unknown_service_tier_in_batch_rows():
    body = completion_body() | {"service_tier": "standby"}
    parsed = _result_from_row({"custom_id": "a", "response": {"status_code": 200, "body": body}})
    assert isinstance(parsed, ChatCompletion)
    assert parsed.choices[0].message.content == "hello"

    bad_status = _result_from_row({"custom_id": "a", "response": {"status_code": 429, "body": "rate limited"}})
    assert isinstance(bad_status, Exception)
    assert "429" in str(bad_status)


def test_handles_partial_results_and_missing_requests():
    batcher = object.__new__(OpenRouterBatcher)
    batch = SimpleNamespace(id="batch-1", requests={"a": object(), "b": object()})
    info = OpenRouterBatchInfo(
        status="completed",
        results=[{"custom_id": "a", "response": {"status_code": 200, "body": completion_body()}}],
    )
    results = asyncio.run(batcher._handle_batch_result(batch, info))  # noqa: SLF001
    assert isinstance(results["a"], ChatCompletion)
    assert isinstance(results["b"], RuntimeError)

    failed = asyncio.run(
        batcher._handle_batch_result(  # noqa: SLF001
            batch, OpenRouterBatchInfo(status="failed", results=None, error="expired")
        )
    )
    assert all(isinstance(value, RuntimeError) for value in failed.values())


def test_batch_judge_resolves_to_the_registered_provider(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    spec = JudgeSpec(
        requested="judge/model",
        slug="judge/model",
        version="judge/model-v1",
        effort="low",
        batch=True,
    )
    model = judge_model(spec, batch_size=7)
    assert model.config.batch is not None
    assert model.config.batch.size == 7
    assert model.config.reasoning_effort == "low"
    assert model.api.__class__.__name__ == "OpenRouterBatchAPI"


def test_batch_provider_routes_requests_through_its_batcher(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    spec = JudgeSpec(
        requested="judge/model",
        slug="judge/model",
        version="judge/model-v1",
        effort="low",
        batch=True,
    )
    api = judge_model(spec).api
    expected = ChatCompletion.model_validate(completion_body())
    seen = {}

    class FakeBatcher:
        async def generate_for_request(self, request):
            seen["request"] = request
            return expected

    api._batcher = FakeBatcher()  # noqa: SLF001
    result = asyncio.run(
        api._generate_completion(  # noqa: SLF001
            {"model": "judge/model", "messages": [{"role": "user", "content": "hi"}]},
            GenerateConfig(batch=BatchConfig(size=2)),
        )
    )
    assert result is expected
    assert seen["request"]["model"] == "judge/model"


def test_submit_batches_caps_batch_size_to_items(monkeypatch):
    import pytest

    from chattest import batch as batch_module

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    spec = JudgeSpec(
        requested="judge/model",
        slug="judge/model",
        version="judge/model-v1",
        effort="low",
        batch=True,
    )
    payloads = []

    class FakeResponse:
        _count = 0

        def raise_for_status(self):
            return None

        def json(self):
            type(self)._count += 1
            return {"id": f"batch-{type(self)._count}"}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, path, json):
            payloads.append(json["requests"])
            return FakeResponse()

    monkeypatch.setattr(batch_module, "_sync_client", lambda api_key: FakeClient())
    items = [(f"key-{i}", "prompt", "answer") for i in range(14)]

    # batch_size larger than the workload sends a single batch of 14, never padded to 100.
    created = batch_module.submit_batches(spec, CRITERIA, items, batch_size=100)
    assert len(created) == 1
    assert len(next(iter(created.values()))) == 14
    assert len(payloads) == 1 and len(payloads[0]) == 14

    # smaller ceilings still chunk correctly.
    payloads.clear()
    FakeResponse._count = 0
    created = batch_module.submit_batches(spec, CRITERIA, items, batch_size=10)
    assert sorted(len(keys) for keys in created.values()) == [4, 10]

    assert batch_module.submit_batches(spec, CRITERIA, [], batch_size=100) == {}
    with pytest.raises(ValueError):
        batch_module.submit_batches(spec, CRITERIA, items, batch_size=0)
