from __future__ import annotations

from inspect_ai import eval
from inspect_ai.model import ModelOutput, get_model

from chattest.catalog import ResolvedModel
from chattest.inputs import Case
from chattest.tasks import TOOLS, generation_task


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
