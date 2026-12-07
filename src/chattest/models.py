"""Build inspect-ai model objects for candidates and judges."""

from __future__ import annotations

import os

from inspect_ai.model import BatchConfig, GenerateConfig, Model, ResponseSchema, get_model

from . import batch as _batch  # noqa: F401 - registers the openrouter_batch provider
from .attribution import openrouter_headers
from .catalog import JudgeSpec, ResolvedModel
from .scorers import VERDICT_SCHEMA

PROVIDER_ARGS = {"require_parameters": True}
DEFAULT_JUDGE_BATCH_SIZE = 100
# OpenRouter pre-authorizes (prompt + max_tokens) at the model's output price,
# so leaving max_tokens unset lets it default to 65536 and trip a 402 even
# when the balance easily covers actual usage. Verdicts are <300 tokens;
# answers in this eval peak around 5k tokens.
JUDGE_MAX_TOKENS = 2048
CANDIDATE_MAX_TOKENS = 8192


def _api_key() -> str | None:
    return os.environ.get("OPENROUTER_API_KEY", "").strip() or None


def candidate_model(candidate: ResolvedModel) -> Model:
    return get_model(
        f"openrouter/{candidate.slug}",
        api_key=_api_key(),
        provider=PROVIDER_ARGS,
        config=GenerateConfig(
            max_tokens=CANDIDATE_MAX_TOKENS,
            extra_headers=openrouter_headers(),
        ),
    )


def judge_config(judge: JudgeSpec, *, batch_size: int = DEFAULT_JUDGE_BATCH_SIZE) -> GenerateConfig:
    return GenerateConfig(
        max_tokens=JUDGE_MAX_TOKENS,
        reasoning_effort=None if judge.effort == "provider-default" else judge.effort,
        response_schema=ResponseSchema(
            name="conversation_verdict",
            json_schema=VERDICT_SCHEMA,
            strict=True,
        ),
        batch=BatchConfig(size=batch_size) if judge.batch else None,
        extra_headers=openrouter_headers(),
    )


def judge_model(judge: JudgeSpec, *, batch_size: int = DEFAULT_JUDGE_BATCH_SIZE) -> Model:
    prefix = "openrouter_batch" if judge.batch else "openrouter"
    return get_model(
        f"{prefix}/{judge.slug}",
        api_key=_api_key(),
        provider=PROVIDER_ARGS,
        config=judge_config(judge, batch_size=batch_size),
    )
