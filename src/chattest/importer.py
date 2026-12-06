"""Create inspect generation logs from the previous runner's cached answers."""

from __future__ import annotations

from pathlib import Path

from inspect_ai import eval
from inspect_ai.log import write_eval_log

from .catalog import ResolvedModel
from .inputs import Case
from .legacy import import_samples, replay_legacy
from .manifest import generation_log_path, generations_dir, record_generation
from .tasks import generation_task


def run_import(
    root: Path,
    candidates: list[ResolvedModel],
    cases: list[Case],
    system_prompt: str,
    *,
    display: str = "none",
) -> dict[str, Path]:
    complete, samples, misses = import_samples(root, candidates, cases, system_prompt)
    for miss in misses:
        print(f"Skipped import: {miss}", flush=True)
    if not complete:
        print("No candidate has a complete set of saved answers; nothing imported.", flush=True)
        return {}
    staging = generations_dir(root) / ".staging"
    staging.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for candidate in complete:
        candidate_samples = [
            sample for sample in samples if sample.metadata and sample.metadata["model"] == candidate.requested
        ]
        task = generation_task(
            cases,
            [candidate],
            system_prompt,
            solver=replay_legacy(root),
            samples=candidate_samples,
        )
        logs = eval(
            task,
            model="mockllm/model",
            log_dir=str(staging),
            display=display,
            score=False,
            cache=False,
        )
        if len(logs) != 1:
            raise RuntimeError(f"Expected one import log for {candidate.requested}, got {len(logs)}")
        log = logs[0]
        log.eval.model = candidate.slug
        log.eval.model_args = {"imported_from": "responses/cache"}
        stable = generation_log_path(root, candidate)
        write_eval_log(log, stable)
        staged = Path(str(log.location))
        if staged.exists():
            staged.unlink()
        record_generation(root, candidate, stable, imported=True)
        written[candidate.requested] = stable
        print(f"Imported {len(candidate_samples)} answers for {candidate.requested} -> {stable}", flush=True)
    return written
