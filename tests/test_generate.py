from __future__ import annotations

import pytest
from inspect_ai import eval
from inspect_ai.log import EvalError, read_eval_log, write_eval_log

from chattest.catalog import ResolvedModel
from chattest.generate import run_generation
from chattest.inputs import Case
from chattest.manifest import generation_log_path
from chattest.tasks import generation_task


def candidate() -> ResolvedModel:
    return ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )


def write_generation_log(root, cases, resolved) -> None:
    task = generation_task(cases, [resolved], "System")
    log = eval(
        task,
        model="mockllm/model",
        display="none",
        log_dir=str(root / "staging"),
        score=False,
    )[0]
    path = generation_log_path(root, resolved)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(log, path)


def test_skips_a_candidate_whose_log_exists(tmp_path, monkeypatch):
    cases = [Case("Case", "Prompt")]
    resolved = candidate()
    write_generation_log(tmp_path, cases, resolved)

    monkeypatch.setattr("chattest.generate.eval", lambda *args, **kwargs: pytest.fail("eval was called"))

    assert run_generation(tmp_path, [resolved], cases, "System") == {}


def test_dry_run_reports_work_without_calling_the_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("chattest.generate.eval", lambda *args, **kwargs: pytest.fail("eval was called"))

    assert run_generation(tmp_path, [candidate()], [Case("Case", "Prompt")], "System", dry_run=True) == {}

    output = capsys.readouterr().out
    assert "Would generate lab/model" in output
    assert "no API calls" not in output
    assert "Dry run: 1 generation(s) would run" in output


def test_dry_run_reports_nothing_to_do(tmp_path, monkeypatch, capsys):
    cases = [Case("Case", "Prompt")]
    resolved = candidate()
    write_generation_log(tmp_path, cases, resolved)
    monkeypatch.setattr("chattest.generate.eval", lambda *args, **kwargs: pytest.fail("eval was called"))

    assert run_generation(tmp_path, [resolved], cases, "System", dry_run=True) == {}

    assert "nothing to generate; no API calls" in capsys.readouterr().out


def test_force_regenerates_and_disables_the_answer_cache(tmp_path, monkeypatch):
    cases = [Case("Case", "Prompt")]
    resolved = candidate()
    write_generation_log(tmp_path, cases, resolved)
    seen = {}

    def fake_eval(*args, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr("chattest.generate.eval", fake_eval)

    with pytest.raises(RuntimeError, match="Expected one eval log"):
        run_generation(tmp_path, [resolved], cases, "System", force=True)

    assert seen["cache"] is False


def test_reruns_when_a_logged_sample_failed(tmp_path, monkeypatch, capsys):
    cases = [Case("Case", "Prompt")]
    resolved = candidate()
    write_generation_log(tmp_path, cases, resolved)
    path = generation_log_path(tmp_path, resolved)
    log = read_eval_log(path)
    log.samples[0].error = EvalError(message="boom", traceback="", traceback_ansi="")
    write_eval_log(log, path)
    monkeypatch.setattr("chattest.generate.eval", lambda *args, **kwargs: pytest.fail("eval was called"))

    run_generation(tmp_path, [resolved], cases, "System", dry_run=True)

    assert "Would generate lab/model" in capsys.readouterr().out


def test_reruns_when_the_log_has_fewer_samples_than_cases(tmp_path, monkeypatch, capsys):
    resolved = candidate()
    write_generation_log(tmp_path, [Case("One", "First")], resolved)
    monkeypatch.setattr("chattest.generate.eval", lambda *args, **kwargs: pytest.fail("eval was called"))

    cases = [Case("One", "First"), Case("Two", "Second")]
    run_generation(tmp_path, [resolved], cases, "System", dry_run=True)

    assert "Would generate lab/model" in capsys.readouterr().out
