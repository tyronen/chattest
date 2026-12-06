"""Run the generation phase: one inspect eval per candidate, answers cached forever."""

from __future__ import annotations

import shutil
from pathlib import Path

from inspect_ai import eval
from inspect_ai.model import CachePolicy

from .catalog import ResolvedModel
from .inputs import Case
from .manifest import generation_log_path, generations_dir, record_generation
from .models import candidate_model
from .tasks import generation_task


def run_generation(
    root: Path,
    candidates: list[ResolvedModel],
    cases: list[Case],
    system_prompt: str,
    *,
    display: str = "none",
    limit: int | None = None,
    mode: str = "lowest",
) -> dict[str, Path]:
    staging = generations_dir(root) / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for candidate in candidates:
        task = generation_task(cases, [candidate], system_prompt)
        logs = eval(
            task,
            model=candidate_model(candidate),
            log_dir=str(staging),
            display=display,
            score=False,
            fail_on_error=False,
            limit=limit,
            cache=CachePolicy(expiry=None, scopes={"chattest": candidate.version}),
        )
        if len(logs) != 1:
            raise RuntimeError(f"Expected one eval log for {candidate.requested}, got {len(logs)}")
        log = logs[0]
        stable = generation_log_path(root, candidate)
        _move_log(log.location, stable)
        record_generation(root, candidate, stable, imported=False, mode=mode)
        written[candidate.requested] = stable
        print(f"Generated {candidate.requested} -> {stable}", flush=True)
    return written


def _move_log(location, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if location is None:
        raise RuntimeError("inspect eval did not write a log")
    source = Path(str(location))
    if not source.exists():
        raise RuntimeError(f"inspect eval log is missing: {source}")
    if source.resolve() == destination.resolve():
        return
    shutil.move(str(source), str(destination))
