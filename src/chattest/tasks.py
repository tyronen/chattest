"""Inspect tasks for generating answers and replaying imported answers."""

from __future__ import annotations

from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.solver import Generate, Solver, TaskState, solver, system_message

from .catalog import ResolvedModel
from .dataset import build_samples
from .inputs import Case

TOOLS = [{"type": "openrouter:" + name} for name in ("web_search", "datetime", "web_fetch")]


@solver
def answer_with_openrouter_tools() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        config: dict = {"extra_body": {"tools": TOOLS}}
        reasoning = state.metadata.get("reasoning")
        if reasoning:
            if "effort" in reasoning:
                config["reasoning_effort"] = reasoning["effort"]
            elif "enabled" in reasoning:
                config["extra_body"]["reasoning"] = {"enabled": reasoning["enabled"]}
        return await generate(state, tool_calls="none", **config)

    return solve


def generation_task(
    cases: list[Case],
    candidates: list[ResolvedModel],
    system_prompt: str,
    *,
    solver: Solver | None = None,
    samples: list[Sample] | None = None,
) -> Task:
    return Task(
        name="chattest_generation",
        dataset=samples if samples is not None else build_samples(cases, candidates),
        solver=[system_message(system_prompt), solver or answer_with_openrouter_tools()],
        scorer=None,
        metadata={"candidates": [c.requested for c in candidates], "cases": [c.title for c in cases]},
    )
