"""Reconstruct the CSV and JSON reports from scored inspect logs."""

from __future__ import annotations

import csv
import json
from io import StringIO
from pathlib import Path
from statistics import median

from inspect_ai.log import EvalSample, read_eval_log

from .catalog import JudgeSpec
from .inputs import read_cases
from .manifest import load_manifest, score_log_path
from .scorers import MIN_SCORE

PRICING_REPORT = "model-prices.csv"
EFFECTIVE_PRICE_COLUMN = "effective price (USD/MTok)"


def _usage(usage) -> dict | None:
    return usage.model_dump(exclude_none=True) if usage is not None else None


def _row(sample: EvalSample) -> dict:
    meta = sample.metadata or {}
    row = {
        "model": meta.get("model"),
        "model_version": meta.get("model_version"),
        "topic": meta.get("topic"),
        "reasoning_level": meta.get("reasoning_level"),
        "reasoning": meta.get("reasoning"),
    }
    if sample.error is not None:
        return dict(row, status="error", stage="generation", reason=sample.error.message)
    output = sample.output
    row.update(
        latency_seconds=meta.get("legacy_latency_seconds", sample.total_time),
        response_usage=_usage(output.usage) if output else None,
        response_reasoning_label=meta.get("legacy_reasoning_label"),
        imported=bool(meta.get("imported")),
    )
    score = (sample.scores or {}).get("rubric")
    if score is None:
        return dict(row, status="error", stage="judge", reason="missing rubric score")
    metadata = score.metadata or {}
    value = float(score.value)
    passed = bool(metadata.get("pass")) and value >= MIN_SCORE
    return dict(
        row,
        status="pass" if passed else "fail",
        **{"pass": bool(metadata.get("pass"))},
        score=value,
        reason=score.explanation,
        judge_reasoning=metadata.get("judge_effort"),
        judge_reasoning_source=metadata.get("judge_reasoning_source"),
        judge_usage=metadata.get("judge_usage"),
        generation_id=metadata.get("generation_id"),
        verdict_source=metadata.get("source"),
    )


def _order(rows: list[dict], root: Path) -> list[dict]:
    manifest = load_manifest(root)
    models = {name: rank for rank, name in enumerate(manifest.get("generations", {}))}
    topics = {}
    try:
        topics = {case.title: rank for rank, case in enumerate(read_cases(root / "user-messages.md"))}
    except OSError:
        pass
    return sorted(
        rows,
        key=lambda row: (
            models.get(row["model"], len(models)),
            topics.get(row["topic"], len(topics)),
            str(row["topic"]),
        ),
    )


def read_results(root: Path, judge: JudgeSpec) -> list[dict]:
    path = score_log_path(root, judge)
    if not path.exists():
        return []
    log = read_eval_log(path)
    return _order([_row(sample) for sample in (log.samples or [])], root)


def total_cost(rows: list[dict], field: str) -> float | None:
    costs = [row[field]["total_cost"] for row in rows if (row.get(field) or {}).get("total_cost") is not None]
    return sum(costs) if costs else None


def summarize(results: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for row in results:
        grouped.setdefault(row["model"], []).append(row)
    summary = {}
    for model, rows in grouped.items():
        latencies = [row["latency_seconds"] for row in rows if row.get("latency_seconds") is not None]
        scores = [row["score"] for row in rows if "score" in row]
        summary[model] = {
            "model_version": rows[0].get("model_version"),
            "reasoning_level": rows[0].get("reasoning_level"),
            "passed": sum(row["status"] == "pass" for row in rows),
            "judged": len(scores),
            "errors": sum(row["status"] == "error" for row in rows),
            "mean_score": sum(scores) / len(scores) if scores else None,
            "median_latency_seconds": median(latencies) if latencies else None,
            "response_cost_usd": total_cost(rows, "response_usage"),
            "judge_cost_usd": total_cost(rows, "judge_usage"),
        }
    return summary


def number(value) -> str:
    return "" if value is None else f"{value:.3f}"


def judge_efforts(results: list[dict]) -> list[str]:
    return sorted({row["judge_reasoning"] for row in results if row.get("judge_reasoning")})


def write_judge_csv(path: Path, results: list[dict]) -> None:
    details = StringIO(newline="")
    writer = csv.writer(details)
    writer.writerow(
        ["Model", "Candidate reasoning", "Message", "Judge reasoning", "Result", "Score", "Latency (s)", "Reason"]
    )
    for row in results:
        writer.writerow(
            (
                row["model"],
                row.get("reasoning_level"),
                row.get("topic"),
                row.get("judge_reasoning"),
                row["status"],
                number(row.get("score")),
                number(row.get("latency_seconds")),
                row["reason"],
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(details.getvalue(), encoding="utf-8")


def write_report(root: Path, output: Path, judge: JudgeSpec, mode: str, results: list[dict]) -> None:
    _write_json(
        output / f"{judge.report_stem}.json",
        {
            "judge": judge.requested,
            "judge_version": judge.version,
            "judge_backend": "openrouter_batch" if judge.batch else "openrouter",
            "judge_reasoning": judge.effort,
            "judge_reasoning_used": judge_efforts(results),
            "candidate_reasoning_mode": mode,
            "min_score": MIN_SCORE,
            "summary": summarize(results),
            "results": results,
        },
    )
    write_judge_csv(output / f"{judge.report_stem}.csv", results)


def read_effective_prices(path: Path) -> dict[str, str]:
    try:
        with path.open(encoding="utf-8", newline="") as file:
            return {row["model version"]: row[EFFECTIVE_PRICE_COLUMN] for row in csv.DictReader(file)}
    except FileNotFoundError:
        return {}


def read_effective_prices_by_model(path: Path) -> dict[str, str]:
    """Map requested model IDs to effective prices for the HTML report."""
    try:
        with path.open(encoding="utf-8", newline="") as file:
            return {row["model"]: row[EFFECTIVE_PRICE_COLUMN] for row in csv.DictReader(file)}
    except FileNotFoundError:
        return {}


def write_aggregate(output: Path, reports: list[tuple[JudgeSpec, list[dict]]]) -> None:
    names = [judge.requested.rsplit("/", 1)[-1] for judge, _ in reports]
    name_counts = {name: names.count(name) for name in names}
    labels = []
    for name, (judge, results) in zip(names, reports, strict=True):
        efforts = judge_efforts(results)
        effort = "mixed" if len(efforts) > 1 else (efforts or [judge.effort])[0]
        labels.append(f"{name}-{effort}" if name == "muse-wonder" or name_counts[name] > 1 else name)
    summaries = [summarize(results) for _, results in reports]
    case_counts: dict[str, int] = {}
    for row in reports[0][1]:
        case_counts[row["model"]] = case_counts.get(row["model"], 0) + 1
    prices = read_effective_prices(output / PRICING_REPORT)

    data = StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow(
        [
            "model version",
            "candidate reasoning",
            *(f"{label} pass" for label in labels),
            "mean pass",
            *(f"{label} score" for label in labels),
            "mean score",
            *([EFFECTIVE_PRICE_COLUMN] if prices else []),
        ]
    )
    for model, first in summaries[0].items():
        rows = [summary[model] for summary in summaries]
        passes = [row["passed"] if row["judged"] else None for row in rows]
        scores = [row["mean_score"] for row in rows]
        complete = all(row["judged"] == case_counts[model] for row in rows)
        mean_pass = number(sum(passes) / len(passes)).rstrip("0").rstrip(".") if complete else ""
        mean_score = number(sum(scores) / len(scores)) if complete else ""
        version = first["model_version"] or model
        writer.writerow(
            [
                version,
                first["reasoning_level"] or "",
                *passes,
                mean_pass,
                *(number(score) for score in scores),
                mean_score,
                *([prices.get(version, "")] if prices else []),
            ]
        )
    (output / "results.csv").write_text(data.getvalue(), encoding="utf-8")


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
