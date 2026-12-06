"""Import the previous runner's cached answers and verdicts into inspect logs."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageAssistant, ModelOutput, ModelUsage
from inspect_ai.solver import Generate, Solver, TaskState, solver

from .catalog import JudgeSpec, ResolvedModel
from .dataset import sample_id, sample_metadata
from .inputs import Case, read_cases
from .scorers import VerdictCache
from .tasks import TOOLS

CACHE_DIR = Path("responses") / "cache"
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def fingerprint(*values) -> str:
    data = json.dumps(values, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return sha256(data).hexdigest()


def response_key(version: str, system_prompt: str, prompt: str, reasoning: dict | None) -> str:
    if reasoning == {"enabled": False}:
        reasoning = {"effort": "none"}
    return fingerprint(version, system_prompt, prompt, TOOLS, reasoning)


def reasoning_tokens(response: dict) -> int:
    usage = (response.get("raw") or {}).get("usage") or {}
    return ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)


class LegacyResponses:
    """Find a candidate's saved answer for a case by recomputing the legacy key."""

    def __init__(self, root: Path, system_prompt: str):
        self.root = root
        self.system_prompt = system_prompt

    def _read(self, key: str) -> dict | None:
        try:
            return json.loads((self.root / CACHE_DIR / f"{key}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def find(self, candidate: ResolvedModel, case: Case) -> tuple[str, dict] | None:
        key = response_key(candidate.version, self.system_prompt, case.prompt, candidate.reasoning)
        response = self._read(key)
        if response is not None:
            return key, response
        default = candidate.default_reasoning_level
        if candidate.reasoning is None and default in ("on", "off"):
            equivalent = {"enabled": default == "on"}
        elif candidate.reasoning is None and default in EFFORTS:
            equivalent = {"effort": default}
        elif candidate.reasoning is not None and default == candidate.reasoning_label:
            equivalent = None
        else:
            return None
        alternate = response_key(candidate.version, self.system_prompt, case.prompt, equivalent)
        response = self._read(alternate)
        if response is None or (default in ("none", "off") and reasoning_tokens(response) > 0):
            return None
        return alternate, response


def usage_from_raw(raw: dict | None) -> ModelUsage | None:
    if not raw:
        return None
    details = raw.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens") or 0
    cache_write = details.get("cache_write_tokens") or 0
    completion_details = raw.get("completion_tokens_details") or {}
    return ModelUsage(
        input_tokens=max((raw.get("prompt_tokens") or 0) - cached - cache_write, 0),
        output_tokens=raw.get("completion_tokens") or 0,
        total_tokens=raw.get("total_tokens") or 0,
        input_tokens_cache_read=cached,
        input_tokens_cache_write=cache_write,
        reasoning_tokens=completion_details.get("reasoning_tokens"),
        total_cost=raw.get("cost"),
    )


@solver
def replay_legacy(root: Path) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        key = state.metadata["legacy_response_key"]
        response = json.loads((root / CACHE_DIR / f"{key}.json").read_text(encoding="utf-8"))
        answer = response["answer"]
        output = ModelOutput.from_content(model=str(state.model), content=answer)
        output.usage = usage_from_raw((response.get("raw") or {}).get("usage"))
        state.output = output
        state.messages.append(ChatMessageAssistant(content=answer, model=str(state.model)))
        state.metadata["legacy_latency_seconds"] = response.get("latency_seconds")
        state.metadata["legacy_reasoning_label"] = response.get("reasoning_label")
        state.metadata["imported"] = True
        state.completed = True
        return state

    return solve


def import_samples(
    root: Path, candidates: list[ResolvedModel], cases: list[Case], system_prompt: str
) -> tuple[list[ResolvedModel], list[Sample], list[str]]:
    """Return candidates with a complete set of saved answers, their samples, and misses."""
    responses = LegacyResponses(root, system_prompt)
    complete: list[ResolvedModel] = []
    samples: list[Sample] = []
    misses: list[str] = []
    for candidate in candidates:
        found = [(case, responses.find(candidate, case)) for case in cases]
        if any(response is None for _, response in found):
            missed = [case.title for case, response in found if response is None]
            misses.append(f"{candidate.requested} ({len(missed)} missing: {', '.join(missed)})")
            continue
        complete.append(candidate)
        for case, (key, _response) in found:
            metadata = sample_metadata(candidate, case)
            metadata["legacy_response_key"] = key
            samples.append(Sample(id=sample_id(candidate, case), input=case.prompt, target="", metadata=metadata))
    return complete, samples, misses


def seed_verdicts(root: Path, judge: JudgeSpec, cache: VerdictCache) -> int:
    """Copy matching OpenRouter verdicts from the legacy reports into the cache."""
    # Legacy reports name the case by title; the verdict key uses the full prompt.
    prompts = {case.title: case.prompt for case in read_cases(root / "user-messages.md")}
    seeded = 0
    for report_path in sorted((root / "evaluation-results").glob("results-*.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("judge_backend") != "openrouter":
            continue
        if report.get("judge_version") != judge.version:
            continue
        if report.get("judge_reasoning") != judge.effort:
            continue
        for row in report.get("results") or []:
            if row.get("status") not in ("pass", "fail") or "score" not in row:
                continue
            if not isinstance(row.get("pass"), bool) or not isinstance(row.get("reason"), str):
                continue
            try:
                response = json.loads((root / row["response_file"]).read_text(encoding="utf-8"))
                answer = response["answer"]
            except (KeyError, FileNotFoundError, json.JSONDecodeError):
                continue
            prompt = prompts.get(row["topic"])
            if prompt is None:
                continue
            key = cache.key(judge, prompt, answer)
            if cache.read(key) is not None:
                continue
            cache.write(
                key,
                {
                    "pass": bool(row["pass"]),
                    "score": float(row["score"]),
                    "reason": row["reason"],
                    "judge_usage": row.get("usage"),
                    "generation_id": row.get("generation_id"),
                    "judge_reasoning": row.get("judge_reasoning", judge.effort),
                    "judge_reasoning_source": row.get("judge_reasoning_source"),
                    "source": "legacy",
                },
            )
            seeded += 1
    return seeded
