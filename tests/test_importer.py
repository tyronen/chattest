from __future__ import annotations

import json

from inspect_ai import eval
from inspect_ai.log import read_eval_log
from inspect_ai.model import ModelOutput, get_model

from chattest.catalog import ResolvedModel
from chattest.importer import run_import
from chattest.inputs import Case
from chattest.legacy import response_key
from chattest.tasks import TOOLS, generation_task


def test_import_replays_saved_answers_into_a_generation_log(tmp_path):
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )
    case = Case("Case title", "The full prompt.")
    key = response_key(candidate.version, "System prompt.", case.prompt, candidate.reasoning)
    answer_path = tmp_path / "responses" / "cache" / f"{key}.json"
    answer_path.parent.mkdir(parents=True)
    answer_path.write_text(
        json.dumps(
            {
                "answer": "A saved answer.",
                "latency_seconds": 1.25,
                "reasoning_label": "low",
                "raw": {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}},
            }
        ),
        encoding="utf-8",
    )

    written = run_import(tmp_path, [candidate], [case], "System prompt.", display="none")

    assert list(written) == ["lab/model"]
    log = read_eval_log(written["lab/model"])
    assert log.eval.model == "lab/model"
    assert len(log.samples) == 1
    sample = log.samples[0]
    assert sample.output.completion == "A saved answer."
    assert sample.metadata["imported"] is True
    assert sample.metadata["topic"] == "Case title"
    assert sample.metadata["legacy_latency_seconds"] == 1.25


def test_import_skips_a_candidate_with_missing_answers(tmp_path):
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )
    written = run_import(tmp_path, [candidate], [Case("Case", "Prompt")], "System", display="none")
    assert written == {}


def test_generation_task_builds_samples_with_tools_and_metadata(tmp_path):
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )
    seen = {}

    def output(input, tools, tool_choice, config):
        seen.update(tools=tools, tool_choice=tool_choice, config=config)
        return ModelOutput.from_content(model="mockllm/model", content="answer")

    task = generation_task([Case("Case", "Prompt")], [candidate], "System")
    log = eval(
        task,
        model=get_model("mockllm/model", custom_outputs=output),
        display="none",
        log_dir=str(tmp_path),
        score=False,
    )[0]
    assert len(log.samples) == 1
    sample = log.samples[0]
    assert sample.id == "lab/model::Case"
    assert sample.metadata["reasoning"] == {"effort": "low"}
    assert sample.metadata["model_version"] == "lab/model-v1"
    assert seen["tool_choice"] == "none"
    assert seen["config"].reasoning_effort == "low"
    assert seen["config"].extra_body["tools"] == TOOLS


def test_generation_task_passes_binary_reasoning_through_extra_body(tmp_path):
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="off",
        reasoning={"enabled": False},
    )
    seen = {}

    def output(input, tools, tool_choice, config):
        seen["config"] = config
        return ModelOutput.from_content(model="mockllm/model", content="answer")

    task = generation_task([Case("Case", "Prompt")], [candidate], "System")
    eval(
        task,
        model=get_model("mockllm/model", custom_outputs=output),
        display="none",
        log_dir=str(tmp_path),
        score=False,
    )
    assert seen["config"].reasoning_effort is None
    assert seen["config"].extra_body["reasoning"] == {"enabled": False}
    assert seen["config"].extra_body["tools"] == TOOLS
