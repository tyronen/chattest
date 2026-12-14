"""Score existing generation logs with one judge, without regenerating answers."""

from __future__ import annotations

from pathlib import Path

from inspect_ai import score
from inspect_ai.log import EvalLog, EvalSample, read_eval_log, write_eval_log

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


def _sample_key(sample: EvalSample) -> tuple[str, int]:
    return sample.id, sample.epoch


def _same_answer(left: EvalSample, right: EvalSample) -> bool:
    return (left.metadata or {}).get("prompt") == (right.metadata or {}).get("prompt") and (
        left.output.completion if left.output else None
    ) == (right.output.completion if right.output else None)


def plan_judging(combined: EvalLog, existing: EvalLog | None, *, force: bool) -> list[EvalSample]:
    """Generation samples that are not already judged in the existing score log."""
    samples = combined.samples or []
    if force or existing is None:
        return list(samples)
    judged = {_sample_key(sample): sample for sample in (existing.samples or [])}
    pending = []
    for sample in samples:
        previous = judged.get(_sample_key(sample))
        if previous is None or not _same_answer(previous, sample):
            pending.append(sample)
    return pending


def _with_samples(log: EvalLog, samples: list[EvalSample]) -> EvalLog:
    return log.model_copy(update={"samples": samples})


def merge_samples(
    combined: EvalLog,
    existing: EvalLog | None,
    scored: EvalLog,
) -> list[EvalSample]:
    """Keep prior verdicts, slot in the newly scored samples, and retain any extras."""
    judged = {_sample_key(sample): sample for sample in ((existing.samples or []) if existing else [])}
    fresh = {_sample_key(sample): sample for sample in (scored.samples or [])}
    merged: list[EvalSample] = []
    seen: set[tuple[str, int]] = set()
    for sample in combined.samples or []:
        key = _sample_key(sample)
        merged_sample = judged.get(key)
        if merged_sample is None:
            merged_sample = fresh.get(key, sample)
        merged.append(merged_sample)
        seen.add(key)
    merged.extend(sample for key, sample in judged.items() if key not in seen)
    return merged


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
    existing = read_eval_log(path) if path.exists() and not force else None
    combined = combine_logs(list(generation_logs.values()))
    pending = plan_judging(combined, existing, force=force)
    if not pending:
        print(
            f"Skipping {judge.report_stem}: every generation sample is already judged in {path} "
            "(use --force to judge again)",
            flush=True,
        )
        return path
    cache = VerdictCache(verdicts_dir(root))
    if judge.batch:
        return _run_batch_judge(
            root,
            judge,
            combined,
            pending,
            existing,
            cache,
            criteria,
            batch_size=batch_size,
            force=force,
            dry_run=dry_run,
        )
    cached = (
        0
        if force
        else sum(
            1
            for sample in pending
            if cache.read(cache.key(judge, criteria, sample.metadata["prompt"], sample.output.completion)) is not None
        )
    )
    total = len(pending)
    print(
        f"{judge.requested} [{judge.effort}, sync]: {cached} cached verdicts, {total - cached} judgments needed",
        flush=True,
    )
    if dry_run:
        print(
            f"Dry run: {total - cached} judgment(s) would be requested." + ("" if total > cached else " No API calls."),
            flush=True,
        )
        return None
    scored = score(
        _with_samples(combined, pending),
        {"rubric": rubric_scorer(judge, criteria, cache, refresh=force)},
        model="mockllm/model",
        model_roles={"grader": judge_model(judge, batch_size=batch_size)},
        action="overwrite",
        display=display,
    )
    scored.samples = merge_samples(combined, existing, scored)
    write_eval_log(scored, path)
    record_judge(root, judge, path)
    print(f"Saved {judge.report_stem} -> {path}", flush=True)
    return path


def _run_batch_judge(
    root: Path,
    judge: JudgeSpec,
    combined: EvalLog,
    pending: list[EvalSample],
    existing: EvalLog | None,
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

    keys: dict[str, tuple[str, str]] = {}
    for sample in pending:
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
            f"Dry run: {len(unsubmitted)} judgment(s) would be submitted." + ("" if unsubmitted else " No API calls."),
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
        _with_samples(combined, pending),
        {"rubric": rubric_scorer(sync_judge, criteria, cache)},
        model="mockllm/model",
        model_roles={"grader": judge_model(sync_judge, batch_size=batch_size)},
        action="overwrite",
        display="none",
    )
    scored.samples = merge_samples(combined, existing, scored)
    path = score_log_path(root, judge)
    write_eval_log(scored, path)
    record_judge(root, judge, path)
    clear_pending(root, judge.report_stem)
    print(f"Saved {judge.report_stem} -> {path}", flush=True)
    return path
