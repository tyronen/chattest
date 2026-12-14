from __future__ import annotations

import json

import pytest
from inspect_ai import eval
from inspect_ai.log import read_eval_log, write_eval_log
from inspect_ai.model import CachePolicy, ModelOutput, get_model

from chattest.catalog import JudgeSpec, ResolvedModel
from chattest.inputs import Case
from chattest.judge import run_judge
from chattest.scorers import VerdictCache
from chattest.tasks import generation_task

CRITERIA = "### Test rubric\nPass when the answer is useful.\n"


def test_judge_scores_a_generation_log_from_the_verdict_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )
    case = Case("Case title", "The full prompt.")
    task = generation_task([case], [candidate], "System")
    log = eval(
        task,
        model="mockllm/model",
        display="none",
        log_dir=str(tmp_path / "staging"),
        score=False,
        cache=CachePolicy(expiry=None),
    )[0]
    generation_path = tmp_path / "logs" / "generations" / "generation.eval"
    write_eval_log(log, generation_path)
    answer = read_eval_log(generation_path).samples[0].output.completion

    judge = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low")
    cache = VerdictCache(tmp_path / "logs" / "verdicts")
    cache.write(
        cache.key(judge, CRITERIA, case.prompt, answer),
        {"pass": True, "score": 0.8, "reason": "Cached verdict.", "source": "legacy"},
    )

    path = run_judge(tmp_path, judge, {"lab/model": generation_path}, CRITERIA, display="none")

    scored = read_eval_log(path)
    assert len(scored.samples) == 1
    score = scored.samples[0].scores["rubric"]
    assert score.value == 0.8
    assert score.explanation == "Cached verdict."
    assert score.metadata["pass"] is True
    assert score.metadata["source"] == "legacy"


def test_judge_calls_the_grader_and_caches_a_live_verdict(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )
    case = Case("Case title", "The full prompt.")
    task = generation_task([case], [candidate], "System")
    log = eval(task, model="mockllm/model", display="none", log_dir=str(tmp_path / "staging"), score=False)[0]
    generation_path = tmp_path / "logs" / "generations" / "generation.eval"
    write_eval_log(log, generation_path)
    answer = read_eval_log(generation_path).samples[0].output.completion

    seen = {}

    def grader(input, tools, tool_choice, config):
        seen["messages"] = input
        verdict = {"pass": True, "score": 0.75, "reason": "Live verdict."}
        return ModelOutput.from_content(model="mockllm/grader", content=json.dumps(verdict))

    monkeypatch.setattr(
        "chattest.judge.judge_model",
        lambda judge, batch_size=100: get_model("mockllm/grader", custom_outputs=grader),
    )
    judge = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low")
    path = run_judge(tmp_path, judge, {"lab/model": generation_path}, CRITERIA, display="none")

    scored = read_eval_log(path)
    score = scored.samples[0].scores["rubric"]
    assert score.value == 0.75
    assert score.explanation == "Live verdict."
    assert score.metadata["source"] == "live"
    assert CRITERIA in seen["messages"][0].text
    assert json.loads(seen["messages"][1].text) == {"prompt": case.prompt, "output": answer}
    cache = VerdictCache(tmp_path / "logs" / "verdicts")
    assert cache.read(cache.key(judge, CRITERIA, case.prompt, answer))["source"] == "live"


def _generation_log(tmp_path, case, candidate, name="generation.eval"):
    from chattest.tasks import generation_task

    task = generation_task([case], [candidate], "System")
    log = eval(task, model="mockllm/model", display="none", log_dir=str(tmp_path / "staging"), score=False)[0]
    generation_path = tmp_path / "logs" / "generations" / name
    write_eval_log(log, generation_path)
    return generation_path


def _candidate(name: str) -> ResolvedModel:
    return ResolvedModel(
        requested=name,
        slug=name,
        version=f"{name}-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )


def test_batch_judge_submits_and_exits_without_scoring(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )
    case = Case("Case title", "The full prompt.")
    generation_path = _generation_log(tmp_path, case, candidate)

    judge = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low", batch=True)
    created = {}

    def fake_submit(spec, rubric, items, *, batch_size):
        assert rubric == CRITERIA
        assert len(items) == 1
        created["keys"] = [key for key, _, _ in items]
        return {"batch-1": created["keys"]}

    monkeypatch.setattr("chattest.batch.submit_batches", fake_submit)
    result = run_judge(tmp_path, judge, {"lab/model": generation_path}, CRITERIA, display="none")
    assert result is None
    state = json.loads((tmp_path / "logs" / "batches" / "results-judge-model-low.json").read_text())
    assert state["batches"] == {"batch-1": created["keys"]}
    assert not list((tmp_path / "logs" / "scores").glob("*.eval"))


def test_batch_judge_scores_once_everything_is_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )
    case = Case("Case title", "The full prompt.")
    generation_path = _generation_log(tmp_path, case, candidate)

    judge = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low", batch=True)
    cache = VerdictCache(tmp_path / "logs" / "verdicts")
    answer = read_eval_log(generation_path).samples[0].output.completion
    cache.write(
        cache.key(judge, CRITERIA, case.prompt, answer),
        {"pass": True, "score": 0.9, "reason": "Batch verdict.", "source": "batch"},
    )
    path = run_judge(tmp_path, judge, {"lab/model": generation_path}, CRITERIA, display="none")
    assert path is not None
    scored = read_eval_log(path)
    assert scored.samples[0].scores["rubric"].value == 0.9
    assert scored.samples[0].scores["rubric"].metadata["source"] == "batch"
    assert not (tmp_path / "logs" / "batches" / "results-judge-model-low.json").exists()


def _cached_judge_setup(tmp_path, monkeypatch, *, score: float = 0.8):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )
    case = Case("Case title", "The full prompt.")
    generation_path = _generation_log(tmp_path, case, candidate)
    judge = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low")
    cache = VerdictCache(tmp_path / "logs" / "verdicts")
    answer = read_eval_log(generation_path).samples[0].output.completion
    cache.write(
        cache.key(judge, CRITERIA, case.prompt, answer),
        {"pass": True, "score": score, "reason": "Cached verdict.", "source": "legacy"},
    )
    return judge, generation_path


def test_judge_skips_when_the_score_log_exists(tmp_path, monkeypatch):
    judge, generation_path = _cached_judge_setup(tmp_path, monkeypatch)
    path = run_judge(tmp_path, judge, {"lab/model": generation_path}, CRITERIA, display="none")
    monkeypatch.setattr("chattest.judge.score", lambda *args, **kwargs: pytest.fail("score was called"))

    assert run_judge(tmp_path, judge, {"lab/model": generation_path}, CRITERIA, display="none") == path


def test_judge_dry_run_reports_cached_verdicts_without_scoring(tmp_path, monkeypatch, capsys):
    judge, generation_path = _cached_judge_setup(tmp_path, monkeypatch)
    monkeypatch.setattr("chattest.judge.score", lambda *args, **kwargs: pytest.fail("score was called"))

    assert run_judge(tmp_path, judge, {"lab/model": generation_path}, CRITERIA, dry_run=True) is None

    assert "Dry run: 0 judgment(s) would be requested. No API calls." in capsys.readouterr().out


def test_judge_force_ignores_cached_verdicts(tmp_path, monkeypatch):
    judge, generation_path = _cached_judge_setup(tmp_path, monkeypatch, score=0.9)

    def grader(input, tools, tool_choice, config):
        verdict = {"pass": True, "score": 0.4, "reason": "Fresh verdict."}
        return ModelOutput.from_content(model="mockllm/grader", content=json.dumps(verdict))

    monkeypatch.setattr(
        "chattest.judge.judge_model",
        lambda spec, batch_size=100: get_model("mockllm/grader", custom_outputs=grader),
    )

    path = run_judge(tmp_path, judge, {"lab/model": generation_path}, CRITERIA, force=True, display="none")

    score = read_eval_log(path).samples[0].scores["rubric"]
    assert score.value == 0.4
    assert score.explanation == "Fresh verdict."
    assert score.metadata["source"] == "live"


def test_judge_scores_only_generation_logs_missing_from_the_score_log(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    case = Case("Case title", "The full prompt.")
    first_path = _generation_log(tmp_path, case, _candidate("lab/first"), "first.eval")
    second_path = _generation_log(tmp_path, case, _candidate("lab/second"), "second.eval")

    judge = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low")
    cache = VerdictCache(tmp_path / "logs" / "verdicts")
    first_answer = read_eval_log(first_path).samples[0].output.completion
    first_key = cache.key(judge, CRITERIA, case.prompt, first_answer)
    cache.write(first_key, {"pass": True, "score": 0.8, "reason": "Old verdict.", "source": "legacy"})

    first_score_log = run_judge(tmp_path, judge, {"lab/first": first_path}, CRITERIA, display="none")
    # The old verdict must come from the score log, not the cache.
    (tmp_path / "logs" / "verdicts" / f"{first_key}.json").unlink()

    calls = []

    def grader(input, tools, tool_choice, config):
        calls.append(1)
        verdict = {"pass": True, "score": 0.75, "reason": "New verdict."}
        return ModelOutput.from_content(model="mockllm/grader", content=json.dumps(verdict))

    monkeypatch.setattr(
        "chattest.judge.judge_model",
        lambda judge, batch_size=100: get_model("mockllm/grader", custom_outputs=grader),
    )

    path = run_judge(
        tmp_path,
        judge,
        {"lab/first": first_path, "lab/second": second_path},
        CRITERIA,
        display="none",
    )

    assert path == first_score_log
    scored = read_eval_log(path)
    by_id = {sample.id: sample for sample in scored.samples}
    assert len(by_id) == 2
    assert by_id["lab/first::Case title"].scores["rubric"].explanation == "Old verdict."
    assert by_id["lab/second::Case title"].scores["rubric"].explanation == "New verdict."
    assert len(calls) == 1


def test_batch_judge_submits_only_samples_missing_from_the_score_log(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    case = Case("Case title", "The full prompt.")
    first_path = _generation_log(tmp_path, case, _candidate("lab/first"), "first.eval")
    second_path = _generation_log(tmp_path, case, _candidate("lab/second"), "second.eval")

    sync_judge = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low")
    cache = VerdictCache(tmp_path / "logs" / "verdicts")
    first_answer = read_eval_log(first_path).samples[0].output.completion
    first_key = cache.key(sync_judge, CRITERIA, case.prompt, first_answer)
    cache.write(
        first_key,
        {"pass": True, "score": 0.8, "reason": "Old verdict.", "source": "legacy"},
    )
    run_judge(tmp_path, sync_judge, {"lab/first": first_path}, CRITERIA, display="none")
    # The old verdict must come from the score log, not the cache.
    (tmp_path / "logs" / "verdicts" / f"{first_key}.json").unlink()

    judge = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low", batch=True)
    submitted = []

    def fake_submit(spec, rubric, items, *, batch_size):
        submitted.extend(key for key, _, _ in items)
        return {"batch-1": [key for key, _, _ in items]}

    monkeypatch.setattr("chattest.batch.submit_batches", fake_submit)

    assert (
        run_judge(
            tmp_path,
            judge,
            {"lab/first": first_path, "lab/second": second_path},
            CRITERIA,
            display="none",
        )
        is None
    )
    assert len(submitted) == 1
    state = json.loads((tmp_path / "logs" / "batches" / "results-judge-model-low.json").read_text())
    assert [len(keys) for keys in state["batches"].values()] == [1]
