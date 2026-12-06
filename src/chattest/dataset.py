"""Turn cases and resolved candidates into inspect samples."""

from __future__ import annotations

from inspect_ai.dataset import Sample

from .catalog import ResolvedModel
from .inputs import Case


def sample_id(candidate: ResolvedModel, case: Case) -> str:
    return f"{candidate.requested}::{case.title}"


def sample_metadata(candidate: ResolvedModel, case: Case) -> dict:
    return {
        "prompt": case.prompt,
        "topic": case.title,
        "model": candidate.requested,
        "model_version": candidate.version,
        "reasoning_level": candidate.reasoning_label,
        "reasoning": candidate.reasoning,
        "default_reasoning_level": candidate.default_reasoning_level,
        "default_reasoning_source": candidate.default_reasoning_source,
        "batch": candidate.batch,
    }


def build_samples(cases: list[Case], candidates: list[ResolvedModel]) -> list[Sample]:
    return [
        Sample(
            id=sample_id(candidate, case),
            input=case.prompt,
            target="",
            metadata=sample_metadata(candidate, case),
        )
        for candidate in candidates
        for case in cases
    ]
