"""Command line interface for the chattest evaluation pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from .answers import find_answer
from .catalog import fetch_catalog, model_catalog, resolve_judge, resolve_model
from .generate import run_generation
from .importer import run_import
from .inputs import ModelEntry, read_cases, read_model_entries, read_system_prompt
from .judge import run_judge
from .manifest import generation_logs, judge_specs, score_log_path
from .manifest import mode as manifest_mode
from .pricing import write_prices
from .reports import read_results, write_aggregate, write_report

ROOT = Path.cwd()


def _catalog(root: Path, args) -> dict:
    return model_catalog(fetch_catalog(_api_key(), catalog_path=getattr(args, "catalog", None)))


def _api_key() -> str:
    return os.environ.get("OPENROUTER_API_KEY", "").strip()


def _filter_entries(entries: list[ModelEntry], names: list[str], source: str) -> list[ModelEntry]:
    if not names:
        return entries
    wanted = set(names)
    selected = [entry for entry in entries if entry.model_id in wanted or entry.requested in wanted]
    missing = sorted(wanted - {entry.model_id for entry in selected} - {entry.requested for entry in selected})
    if missing:
        raise ValueError(f"Not in {source}: {', '.join(missing)}")
    return selected


def _resolve_candidates(catalog: dict, entries: list[ModelEntry], reasoning: str) -> list:
    candidates = [resolve_model(catalog, entry.model_id, reasoning, batch=entry.batch) for entry in entries]
    for candidate in candidates:
        default = candidate.default_reasoning_level or "unlisted"
        print(
            f"{candidate.requested} -> {candidate.version} "
            f"[{candidate.reasoning_label}, provider default {default}]"
        )
    return candidates


def _cmd_generate(root: Path, args) -> int:
    if not _api_key():
        raise ValueError("Set the OPENROUTER_API_KEY environment variable")
    catalog = _catalog(root, args)
    entries = _filter_entries(read_model_entries(root / "models.txt"), args.models, "models.txt")
    candidates = [
        replace(candidate, batch=False)  # candidates use OpenRouter server tools, which batch cannot run
        for candidate in _resolve_candidates(catalog, entries, args.reasoning)
    ]
    cases = read_cases(root / "user-messages.md")
    system_prompt = read_system_prompt(root / "system-prompt.md")
    run_generation(
        root,
        candidates,
        cases,
        system_prompt,
        display=args.display,
        limit=args.limit,
        mode=args.reasoning,
    )
    return 0


def _cmd_import(root: Path, args) -> int:
    catalog = _catalog(root, args)
    entries = read_model_entries(root / "models.txt")
    candidates = _resolve_candidates(catalog, entries, "lowest")
    cases = read_cases(root / "user-messages.md")
    system_prompt = read_system_prompt(root / "system-prompt.md")
    run_import(root, candidates, cases, system_prompt, display=args.display)
    return 0

def _selected_judges(catalog: dict, root: Path, args) -> list:
    entries = _filter_entries(read_model_entries(root / "judges.txt"), args.judges, "judges.txt")
    judges = []
    for entry in entries:
        judges.append(resolve_judge(catalog, entry, args.reasoning))
    for judge in judges:
        if judge.batch and args.reasoning == "default":
            raise ValueError("Batch judges need an explicit reasoning effort")
        print(
            f"{judge.requested} -> {judge.version} [{judge.effort}, {'batch' if judge.batch else 'sync'}]"
        )
    return judges


def _cmd_judge(root: Path, args) -> int:
    if not _api_key():
        raise ValueError("Set the OPENROUTER_API_KEY environment variable")
    catalog = _catalog(root, args)
    judges = _selected_judges(catalog, root, args)
    logs = generation_logs(root, args.models or None)
    if args.models and len(logs) != len(args.models):
        missing = sorted(set(args.models) - set(logs))
        raise ValueError(f"No generation log for: {', '.join(missing)}")
    if not logs:
        raise ValueError("No generation logs found; run `chattest import` or `chattest generate` first")
    for judge in judges:
        run_judge(
            root,
            judge,
            logs,
            reuse_legacy=args.reuse_legacy,
            display=args.display,
            batch_size=args.batch_size,
        )
    return 0


def _cmd_report(root: Path, args) -> int:
    output = root / "evaluation-results"
    candidate_mode = manifest_mode(root)
    reports = []
    for judge in judge_specs(root):
        if not score_log_path(root, judge).exists():
            print(f"Skipping {judge.requested} [{judge.effort}]: no score log")
            continue
        results = read_results(root, judge)
        write_report(root, output, judge, candidate_mode, results)
        reports.append((judge, results))
    if not reports:
        raise ValueError("No score logs found; run `chattest judge` first")
    write_aggregate(output, reports)
    print(f"Reports and results.csv saved to {output}")
    return int(any(row["status"] == "error" for _, results in reports for row in results))


def _cmd_price(root: Path, args) -> int:
    path = write_prices(root, _catalog(root, args))
    print(f"Saved effective prices to {path}")
    return 0


def _cmd_answer(root: Path, args) -> int:
    answer = find_answer(root, args.title, args.model)
    if answer is None:
        print(f"No answer for {args.title!r} from {args.model}", file=sys.stderr)
        return 1
    print(answer)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chattest", description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Project root (defaults to the current directory)")
    parser.add_argument("--catalog", type=Path, help="Use a saved OpenRouter catalog instead of fetching it")
    parser.add_argument("--display", default="none", help="inspect display mode")
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="Generate answers for models.txt")
    generate.add_argument("models", nargs="*", help="Only these model IDs from models.txt")
    generate.add_argument("--reasoning", choices=("lowest", "default"), default="lowest")
    generate.add_argument("--limit", type=int, help="Limit samples per model (for smoke tests)")
    generate.set_defaults(func=_cmd_generate)

    importer = subparsers.add_parser("import", help="Import answers from responses/cache")
    importer.set_defaults(func=_cmd_import)

    judge = subparsers.add_parser("judge", help="Judge existing generation logs")
    judge.add_argument("models", nargs="*", help="Only these candidates from models.txt")
    judge.add_argument("--judge", dest="judges", action="append", default=[], help="Only this judge from judges.txt")
    judge.add_argument(
        "--reasoning", default="lowest", help="Override judge reasoning effort (lowest, default, or a level)"
    )
    judge.add_argument(
        "--reuse-legacy", action="store_true", help="Reuse matching OpenRouter verdicts from evaluation-results"
    )
    judge.add_argument(
        "--batch-size", type=int, default=100, help="Max requests per batch (capped to outstanding)"
    )
    judge.set_defaults(func=_cmd_judge)

    report = subparsers.add_parser("report", help="Write CSV and JSON reports from scored logs")
    report.set_defaults(func=_cmd_report)

    price = subparsers.add_parser("price", help="Refresh model-prices.csv")
    price.set_defaults(func=_cmd_price)

    answer = subparsers.add_parser("answer", help="Print a generated answer")
    answer.add_argument("title", help="Message title from user-messages.md")
    answer.add_argument("model", help="Model ID from models.txt or the resolved model version")
    answer.set_defaults(func=_cmd_answer)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    api_key = _api_key()
    try:
        return args.func(root, args)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        message = str(exc)
        if api_key:
            message = message.replace(api_key, "[REDACTED]")
        parser.exit(1, f"Error: {message}\n")
        return 1
