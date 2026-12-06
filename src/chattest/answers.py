"""Look up a generated answer from the inspect logs."""

from __future__ import annotations

from pathlib import Path

from inspect_ai.log import read_eval_log

from .manifest import generation_logs


def find_answer(root: Path, title: str, model: str) -> str | None:
    for path in generation_logs(root).values():
        log = read_eval_log(path)
        for sample in log.samples or []:
            metadata = sample.metadata or {}
            if metadata.get("topic") != title:
                continue
            if model not in (metadata.get("model"), metadata.get("model_version")):
                continue
            if sample.output is not None:
                return sample.output.completion
    return None
