"""Score existing generation logs with one judge, without regenerating answers."""

from __future__ import annotations

from pathlib import Path

from inspect_ai import score
from inspect_ai.log import EvalLog, read_eval_log, write_eval_log

from .catalog import JudgeSpec
from .manifest import record_judge, score_log_path, verdicts_dir
from .models import judge_model
from .scorers import VerdictCache, rubric_scorer


def combine_logs(paths: list[Path]) -> EvalLog:
    if not paths:
        raise ValueError("No generation logs to judge; run `chattest generate` first")
    logs = [read_eval_log(path) for path in paths]
    samples = [sample for log in logs for sample in (log.samples or [])]
    if not samples:
        raise ValueError("The generation logs contain no samples")
    combined = logs[0].model_copy(deep=True)
    combined.samples = samples
    combined.eval = combined.eval.model_copy(update={"model": "mockllm/model", "model_args": {}})
    combined.location = None
    return combined


def run_judge(
    root: Path,
    judge: JudgeSpec,
    generation_logs: dict[str, Path],
    criteria: str,
    *,
    display: str = "none",
    batch_size: int = 100,
    force: bool = False,
    dry_run: bool = False,
) -> Path | None:
    """Score generation logs with one judge. Batch judges submit, exit, and finish on a later run."""
    path = score_log_path(root, judge)
    if path.exists() and not force:
        print(
            f"Skipping {judge.report_stem}: {path} exists (use --force to judge again)",
            flush=True,
        )
        return path
    cache = VerdictCache(verdicts_dir(root))
    combined = combine_logs(list(generation_logs.values()))
    if judge.batch:
        return _run_batch_judge(
            root, judge, combined, cache, criteria, batch_size=batch_size, force=force, dry_run=dry_run
        )
    cached = 0 if force else sum(
        1
        for sample in combined.samples or []
        if cache.read(cache.key(judge, criteria, sample.metadata["prompt"], sample.output.completion)) is not None
    )
    total = len(combined.samples or [])
    print(
        f"{judge.requested} [{judge.effort}, sync]: "
        f"{cached} cached verdicts, {total - cached} judgments needed",
        flush=True,
    )
    if dry_run:
        print(
            f"Dry run: {total - cached} judgment(s) would be requested."
            + ("" if total > cached else " No API calls."),
            flush=True,
        )
        return None
    scored = score(
        combined,
        {"rubric": rubric_scorer(judge, criteria, cache, refresh=force)},
        model="mockllm/model",
        model_roles={"grader": judge_model(judge, batch_size=batch_size)},
        action="overwrite",
        display=display,
    )
    write_eval_log(scored, path)
    record_judge(root, judge, path)
    print(f"Saved {judge.report_stem} -> {path}", flush=True)
    return path


def _run_batch_judge(
    root: Path,
    judge: JudgeSpec,
    combined: EvalLog,
    cache: VerdictCache,
    criteria: str,
    *,
    batch_size: int,
    force: bool = False,
    dry_run: bool = False,
) -> Path | None:
    from dataclasses import replace

    from .batch import (
        PENDING_VERSION,
        clear_pending,
        load_pending,
        poll_batches,
        save_pending,
        submit_batches,
    )

    samples = combined.samples or []
    keys: dict[str, tuple[str, str]] = {}
    for sample in samples:
        prompt = sample.metadata["prompt"]
        answer = sample.output.completion
        keys[cache.key(judge, criteria, prompt, answer)] = (prompt, answer)
    total = len(keys)

    state = load_pending(root, judge.report_stem)
    if state and (state.get("judge_version") != judge.version or state.get("judge_effort") != judge.effort):
        print(
            f"{judge.requested} [{judge.effort}, batch]: judge changed since batches were submitted; "
            "ignoring pending batches",
            flush=True,
        )
        state = {}
    if state.get("batches") and not dry_run:
        done, _ = poll_batches(root, judge, cache)
        if done:
            print(f"{judge.requested} [{judge.effort}, batch]: downloaded {done} verdicts", flush=True)
        state = load_pending(root, judge.report_stem)

    cached = 0 if force else sum(1 for key in keys if cache.read(key) is not None)
    pending_keys: set[str] = set()
    for batch_keys in state.get("batches", {}).values():
        pending_keys.update(batch_keys)
    pending_keys &= set(keys)
    unsubmitted = [
        (key, *keys[key]) for key in keys if cache.read(key, fresh=force) is None and key not in pending_keys
    ]

    print(
        f"{judge.requested} [{judge.effort}, batch]: "
        f"{cached}/{total} verdicts cached, {len(pending_keys)} in flight, {len(unsubmitted)} to submit",
        flush=True,
    )
    if dry_run:
        print(
            f"Dry run: {len(unsubmitted)} judgment(s) would be submitted."
            + ("" if unsubmitted else " No API calls."),
            flush=True,
        )
        return None
    if unsubmitted:
        created = submit_batches(judge, criteria, unsubmitted, batch_size=batch_size)
        batches = state.get("batches", {})
        batches.update(created)
        save_pending(
            root,
            judge.report_stem,
            {
                "version": PENDING_VERSION,
                "judge_version": judge.version,
                "judge_effort": judge.effort,
                "batches": batches,
            },
        )
        count = sum(len(keys) for keys in created.values())
        print(
            f"{judge.requested} [{judge.effort}, batch]: submitted {count} judgments "
            f"in {len(created)} batches; rerun `chattest judge` to poll",
            flush=True,
        )
        return None
    if pending_keys:
        print(
            f"{judge.requested} [{judge.effort}, batch]: still in progress; rerun `chattest judge` to poll",
            flush=True,
        )
        return None

    sync_judge = replace(judge, batch=False)
    scored = score(
        combined,
        {"rubric": rubric_scorer(sync_judge, criteria, cache)},
        model="mockllm/model",
        model_roles={"grader": judge_model(sync_judge, batch_size=batch_size)},
        action="overwrite",
        display="none",
    )
    path = score_log_path(root, judge)
    write_eval_log(scored, path)
    record_judge(root, judge, path)
    clear_pending(root, judge.report_stem)
    print(f"Saved {judge.report_stem} -> {path}", flush=True)
    return path
