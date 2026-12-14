"""Run the generation phase: one inspect eval per candidate, answers cached forever."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from inspect_ai import eval
from inspect_ai.log import read_eval_log
from inspect_ai.model import CachePolicy

from .catalog import ResolvedModel
from .inputs import Case
from .manifest import generation_log_path, generations_dir, record_generation
from .models import candidate_model
from .tasks import generation_task


@dataclass(frozen=True)
class GenerationPlan:
    pending: list[ResolvedModel]
    skipped: list[ResolvedModel]


def _log_is_complete(path: Path, expected_samples: int, *, exact: bool) -> bool:
    if not path.exists():
        return False
    try:
        samples = read_eval_log(path).samples or []
    except Exception:
        return False
    if any(sample.error for sample in samples):
        return False
    return len(samples) == expected_samples if exact else len(samples) >= expected_samples


def plan_generation(
    root: Path, candidates: list[ResolvedModel], cases: list[Case], *, force: bool, limit: int | None
) -> GenerationPlan:
    expected = len(cases) if limit is None else min(limit, len(cases))
    pending: list[ResolvedModel] = []
    skipped: list[ResolvedModel] = []
    for candidate in candidates:
        path = generation_log_path(root, candidate)
        if not force and _log_is_complete(path, expected, exact=limit is None):
            skipped.append(candidate)
        else:
            pending.append(candidate)
    return GenerationPlan(pending, skipped)


def run_generation(
    root: Path,
    candidates: list[ResolvedModel],
    cases: list[Case],
    system_prompt: str,
    *,
    display: str = "none",
    limit: int | None = None,
    mode: str = "lowest",
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Path]:
    plan = plan_generation(root, candidates, cases, force=force, limit=limit)
    for candidate in plan.skipped:
        print(
            f"Skipping {candidate.requested}: {generation_log_path(root, candidate)} exists "
            "(use --force to regenerate)",
            flush=True,
        )
    if dry_run:
        for candidate in plan.pending:
            note = " (answer cache disabled by --force)" if force else ""
            print(
                f"Would generate {candidate.requested} -> {generation_log_path(root, candidate)}{note}",
                flush=True,
            )
        if plan.pending:
            print(
                f"Dry run: {len(plan.pending)} generation(s) would run; "
                "API calls are needed unless the answers are cached.",
                flush=True,
            )
        else:
            print("Dry run: nothing to generate; no API calls.", flush=True)
        return {}

    staging = generations_dir(root) / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for candidate in plan.pending:
        task = generation_task(cases, [candidate], system_prompt)
        cache = False if force else CachePolicy(expiry=None, scopes={"chattest": candidate.version})
        logs = eval(
            task,
            model=candidate_model(candidate),
            log_dir=str(staging),
            display=display,
            score=False,
            fail_on_error=False,
            limit=limit,
            cache=cache,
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
