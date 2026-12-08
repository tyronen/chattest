"""OpenRouter Batch API support for inspect-ai judge calls."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, override

import httpx2
from inspect_ai.model import ModelAPI
from inspect_ai.model._generate_config import GenerateConfig, normalized_batch_config
from inspect_ai.model._providers.openrouter import OpenRouterAPI
from inspect_ai.model._providers.util.batch import (
    Batch,
    BatchCheckResult,
    Batcher,
    BatchRequest,
    pop_batch_headers,
)
from inspect_ai.model._registry import modelapi
from inspect_ai.model._retry import ModelRetryConfig, batch_admin_retry_config
from openai import AsyncOpenAI
from openai._types import NOT_GIVEN
from openai.types.chat import ChatCompletion

from .attribution import openrouter_headers

CHAT_ENDPOINT = "/v1/chat/completions"
FINAL_STATUSES = {"completed", "failed", "expired", "cancelled"}
RESULT_PAGE_LIMIT = 1000


class BatchRequestError(Exception):
    """A single request inside an OpenRouter batch failed."""


def batch_payload(batch: list[BatchRequest[ChatCompletion]]) -> dict[str, Any]:
    """Build the OpenRouter batch body, moving merged extra_body fields inline."""
    pop_batch_headers(batch)
    model = str(batch[0].request["model"]).removesuffix(":batch")
    requests = []
    for request in batch:
        body = {
            key: value
            for key, value in request.request.items()
            if key not in {"model", "stream", "stream_options", "extra_headers"} and value is not NOT_GIVEN
        }
        extra_body = body.pop("extra_body", None)
        if extra_body:
            body.update(extra_body)
        requests.append({"custom_id": request.custom_id, "body": body})
    return {
        "endpoint": CHAT_ENDPOINT,
        "model": model,
        "completion_window": "24h",
        "requests": requests,
    }


@dataclass
class OpenRouterBatchInfo:
    status: str
    results: list[dict] | None
    error: str | None = None


class OpenRouterBatcher(Batcher[ChatCompletion, OpenRouterBatchInfo]):
    def __init__(self, client: AsyncOpenAI, config, retry_config: ModelRetryConfig):
        super().__init__(
            config,
            retry_config,
            max_batch_request_count=10_000,
            max_batch_size_mb=200,
        )
        self._base_url = str(client.base_url).rstrip("/")
        self._api_key = str(client.api_key)

    async def _request(self, method: str, path: str, **kwargs) -> dict:
        headers = batch_headers(self._api_key)
        async with httpx2.AsyncClient(base_url=self._base_url, headers=headers, timeout=120) as client:
            response = await client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()

    @override
    async def _create_batch(self, batch: list[BatchRequest[ChatCompletion]]) -> str:
        data = await self._request("POST", "/batches", json=batch_payload(batch))
        if "id" not in data:
            raise RuntimeError(f"OpenRouter batch submit returned no id: {data}")
        return data["id"]

    @override
    async def _check_batch(self, batch: Batch[ChatCompletion]) -> BatchCheckResult[OpenRouterBatchInfo]:
        data = await self._request("GET", f"/batches/{batch.id}")
        status = data.get("status", "validating")
        counts = data.get("request_counts") or {}
        created_at = _unix_timestamp(data.get("created_at"))
        completed_count = counts.get("completed") or 0
        failed_count = counts.get("failed") or 0
        if status not in FINAL_STATUSES:
            return BatchCheckResult(completed_count, failed_count, created_at, None)
        results = data.get("results")
        if status == "completed" and results is None:
            results = await self._paginate_results(batch.id)
        error = (data.get("error") or {}).get("message")
        info = OpenRouterBatchInfo(status=status, results=results, error=error)
        return BatchCheckResult(completed_count, failed_count, created_at, info)

    async def _paginate_results(self, batch_id: str) -> list[dict]:
        rows: list[dict] = []
        cursor = None
        while True:
            params: dict[str, Any] = {"limit": RESULT_PAGE_LIMIT}
            if cursor:
                params["cursor"] = cursor
            data = await self._request("GET", f"/batches/{batch_id}/results", params=params)
            rows.extend(data.get("data") or [])
            cursor = data.get("next_cursor")
            if not data.get("has_more") or not cursor:
                return rows

    @override
    async def _handle_batch_result(
        self, batch: Batch[ChatCompletion], completion_info: OpenRouterBatchInfo
    ) -> dict[str, ChatCompletion | Exception]:
        if completion_info.results is None:
            error = RuntimeError(
                f"Batch {batch.id} ended {completion_info.status}"
                + (f": {completion_info.error}" if completion_info.error else "")
            )
            return dict.fromkeys(batch.requests, error)
        results: dict[str, ChatCompletion | Exception] = {}
        for row in completion_info.results:
            custom_id = row.get("custom_id")
            if not custom_id:
                continue
            results[custom_id] = _result_from_row(row)
        missing = RuntimeError(f"Batch {batch.id} returned no result for this request")
        for custom_id in batch.requests:
            results.setdefault(custom_id, missing)
        return results


def batch_headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} | openrouter_headers()


def _unix_timestamp(value: Any) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        try:
            return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
        except ValueError:
            return int(time.time())
    return int(time.time())


def _result_from_row(row: dict) -> ChatCompletion | Exception:
    if row.get("error"):
        error = row["error"]
        message = error.get("message") if isinstance(error, dict) else str(error)
        return BatchRequestError(message or "unknown batch request error")
    response = row.get("response") or {}
    status_code = response.get("status_code", 200)
    body = response.get("body")
    if status_code and not 200 <= int(status_code) < 300:
        return BatchRequestError(f"HTTP {status_code}: {body}")
    try:
        return ChatCompletion.model_validate(body)
    except Exception:  # noqa: BLE001 - fall through to the sanitized retry below
        pass
    if isinstance(body, dict):
        # OpenRouter batch results can carry provider metadata (e.g.
        # service_tier="standby") that the installed openai package's
        # ChatCompletion model does not accept. It is irrelevant to the
        # verdict, so drop it and revalidate rather than failing the sample.
        sanitized = dict(body)
        sanitized.pop("service_tier", None)
        try:
            return ChatCompletion.model_validate(sanitized)
        except Exception as exc:  # noqa: BLE001 - malformed provider body becomes a sample error
            return BatchRequestError(f"Could not parse batch response body: {exc}")
    return BatchRequestError(f"Could not parse batch response body: {body!r:.200}")


class OpenRouterBatchAPI(OpenRouterAPI):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._batcher: OpenRouterBatcher | None = None

    @override
    async def _generate_completion(self, request: dict[str, Any], config: GenerateConfig) -> ChatCompletion:
        batch_config = normalized_batch_config(config.batch)
        if batch_config is None:
            return await super()._generate_completion(request, config)
        if self._batcher is None:
            retry = batch_admin_retry_config(
                self.model_name,
                config,
                self.should_retry,
                qualified_model_name=self.qualified_model_name,
            )
            self._batcher = OpenRouterBatcher(self.client, batch_config, retry)
        return await self._batcher.generate_for_request(request)


@modelapi(name="openrouter_batch")
def openrouter_batch() -> type[ModelAPI]:
    return OpenRouterBatchAPI


# --- Two-phase batch judging -------------------------------------------------
# `chattest judge` submits OpenRouter batches and exits immediately; a later
# run polls them, caches any finished verdicts, and only scores once every
# judgment is cached. Pending state lives in logs/batches/<stem>.json so it
# survives across invocations. Each request's custom_id is its verdict-cache
# key, so completed rows can be written straight into the VerdictCache.

PENDING_VERSION = 1


def pending_path(root: Path, stem: str) -> Path:
    from .manifest import batches_dir

    return batches_dir(root) / f"{stem}.json"


def _sync_client(api_key: str) -> httpx2.Client:
    base_url = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    headers = {"Authorization": f"Bearer {api_key}"} | openrouter_headers()
    return httpx2.Client(base_url=base_url, headers=headers, timeout=120)


def _api_key() -> str:
    return os.environ.get("OPENROUTER_API_KEY", "").strip()


def judge_request_body(judge, criteria: str, prompt: str, answer: str) -> dict[str, Any]:
    from .models import JUDGE_MAX_TOKENS
    from .scorers import VERDICT_SCHEMA, judge_instructions

    body: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": judge_instructions(criteria)},
            {"role": "user", "content": json.dumps({"prompt": prompt, "output": answer}, ensure_ascii=False)},
        ],
        "max_tokens": JUDGE_MAX_TOKENS,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "conversation_verdict",
                "schema": VERDICT_SCHEMA,
                "strict": True,
            },
        },
        "provider": {"require_parameters": True},
    }
    if judge.effort != "provider-default":
        body["reasoning"] = {"effort": judge.effort}
    return body


def load_pending(root: Path, stem: str) -> dict:
    try:
        state = json.loads(pending_path(root, stem).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(state, dict) or state.get("version") != PENDING_VERSION:
        return {}
    batches = state.get("batches")
    if not isinstance(batches, dict):
        return {}
    return state


def save_pending(root: Path, stem: str, state: dict) -> None:
    path = pending_path(root, stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def clear_pending(root: Path, stem: str) -> None:
    pending_path(root, stem).unlink(missing_ok=True)


def submit_batches(
    judge,
    criteria: str,
    items: list[tuple[str, str, str]],
    *,
    batch_size: int,
) -> dict[str, list[str]]:
    """Submit (cache_key, prompt, answer) items; return {batch_id: [keys]}."""
    if not items:
        return {}
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    # batch_size is a ceiling, never pad: 14 items with batch_size=100 sends one batch of 14.
    chunk_size = min(batch_size, len(items))
    api_key = _api_key()
    if not api_key:
        raise ValueError("Set the OPENROUTER_API_KEY environment variable")
    created: dict[str, list[str]] = {}
    with _sync_client(api_key) as client:
        for index in range(0, len(items), chunk_size):
            chunk = items[index : index + chunk_size]
            payload = {
                "endpoint": CHAT_ENDPOINT,
                "model": judge.slug,
                "completion_window": "24h",
                "requests": [
                    {"custom_id": key, "body": judge_request_body(judge, criteria, prompt, answer)}
                    for key, prompt, answer in chunk
                ],
            }
            response = client.post("/batches", json=payload)
            try:
                response.raise_for_status()
            except Exception as exc:
                detail = response.text[:500]
                raise RuntimeError(f"OpenRouter batch submit failed: {exc}: {detail}") from exc
            data = response.json()
            batch_id = data.get("id")
            if not batch_id:
                raise RuntimeError(f"OpenRouter batch submit returned no id: {data}")
            created[batch_id] = [key for key, _, _ in chunk]
    return created


def poll_batches(root: Path, judge, cache) -> tuple[int, int]:
    """Poll pending batches; cache finished verdicts. Returns (done, pending)."""
    from .scorers import parse_verdict

    state = load_pending(root, judge.report_stem)
    batches: dict[str, list[str]] = state.get("batches", {})
    if not batches:
        return 0, 0
    api_key = _api_key()
    if not api_key:
        raise ValueError("Set the OPENROUTER_API_KEY environment variable")
    done = 0
    with _sync_client(api_key) as client:

        def checked_get(path: str, params: dict[str, Any] | None = None) -> dict:
            response = client.get(path, params=params)
            try:
                response.raise_for_status()
            except Exception as exc:
                detail = response.text[:500]
                raise RuntimeError(f"OpenRouter batch poll failed for {path}: {exc}: {detail}") from exc
            return response.json()

        for batch_id in list(batches.keys()):
            status_data = checked_get(f"/batches/{batch_id}")
            status = status_data.get("status", "validating")
            if status not in FINAL_STATUSES:
                continue
            if status == "completed":
                rows: list[dict] = []
                cursor = None
                while True:
                    params: dict[str, Any] = {"limit": RESULT_PAGE_LIMIT}
                    if cursor:
                        params["cursor"] = cursor
                    page = checked_get(f"/batches/{batch_id}/results", params=params)
                    rows.extend(page.get("data") or [])
                    cursor = page.get("next_cursor")
                    if not page.get("has_more") or not cursor:
                        break
                for row in rows:
                    key = row.get("custom_id")
                    if not key:
                        continue
                    if cache.read(key) is not None:
                        done += 1
                        continue
                    parsed = _result_from_row(row)
                    if isinstance(parsed, Exception):
                        print(f"Batch {batch_id} request {key[:12]} failed: {parsed}", flush=True)
                        continue
                    try:
                        content = parsed.choices[0].message.content or ""
                        verdict = parse_verdict(content)
                    except ValueError as exc:
                        print(f"Batch {batch_id} request {key[:12]} unparseable: {exc}", flush=True)
                        continue
                    usage = parsed.usage.model_dump() if parsed.usage else None
                    cache.write(
                        key,
                        {
                            "pass": verdict["pass"],
                            "score": verdict["score"],
                            "reason": verdict["reason"],
                            "judge_usage": usage,
                            "generation_id": parsed.id,
                            "judge_reasoning": judge.effort,
                            "judge_reasoning_source": (
                                "request" if judge.effort != "provider-default" else "provider-default"
                            ),
                            "source": "batch",
                        },
                    )
                    done += 1
            else:
                error = (status_data.get("error") or {}).get("message")
                print(
                    f"Batch {batch_id} ended with status {status}"
                    + (f": {error}" if error else "")
                    + " - its judgments will be resubmitted",
                    flush=True,
                )
            del batches[batch_id]
    state["batches"] = batches
    save_pending(root, judge.report_stem, state)
    pending = sum(len(keys) for keys in batches.values())
    return done, pending
