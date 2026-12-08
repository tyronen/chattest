from __future__ import annotations

import pytest

from chattest.catalog import JudgeSpec
from chattest.scorers import VerdictCache, parse_verdict, validate_verdict

CRITERIA = "### Test rubric\nPass when the answer is useful.\n"


def judge(effort: str = "low") -> JudgeSpec:
    return JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort=effort)


def test_validates_verdicts():
    assert validate_verdict({"pass": True, "score": 0.8, "reason": "ok"}) == {
        "pass": True,
        "score": 0.8,
        "reason": "ok",
    }
    bad = [
        {"pass": "false", "score": 0.8, "reason": "bad"},
        {"pass": True, "score": True, "reason": "bad"},
        {"pass": True, "score": 1.5, "reason": "bad"},
        {"pass": True, "score": float("nan"), "reason": "bad"},
        {"pass": True, "score": 0.8},
        "not an object",
    ]
    for verdict in bad:
        with pytest.raises(ValueError):
            validate_verdict(verdict)


def test_parses_json_verdict_and_rejects_invalid_json():
    assert parse_verdict('{"pass": false, "score": 0.25, "reason": "no"}')["pass"] is False
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_verdict("not json")


def test_parses_verdict_wrapped_in_markdown_fences():
    fenced = '```json\n{\n  "pass": false,\n  "score": 0,\n  "reason": "empty"\n}\n```'
    verdict = parse_verdict(fenced)
    assert verdict == {"pass": False, "score": 0, "reason": "empty"}
    assert parse_verdict('```\n{"pass": true, "score": 1, "reason": "ok"}\n```')["pass"] is True


def test_cache_round_trips_and_keys_on_every_input(tmp_path):
    cache = VerdictCache(tmp_path / "verdicts")
    spec = judge()
    key = cache.key(spec, CRITERIA, "prompt", "answer")
    assert cache.read(key) is None
    cache.write(key, {"pass": True, "score": 0.9, "reason": "ok"})
    assert cache.read(key) == {"pass": True, "score": 0.9, "reason": "ok"}

    assert cache.key(spec, "other rubric", "prompt", "answer") != key
    assert cache.key(spec, CRITERIA, "other prompt", "answer") != key
    assert cache.key(spec, CRITERIA, "prompt", "other answer") != key
    assert cache.key(judge("high"), CRITERIA, "prompt", "answer") != key
    assert cache.key(
        JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v2", effort="low"),
        CRITERIA,
        "prompt",
        "answer",
    ) != key


def test_cache_overwrites_atomically(tmp_path):
    cache = VerdictCache(tmp_path / "verdicts")
    key = cache.key(judge(), CRITERIA, "prompt", "answer")
    cache.write(key, {"pass": False, "score": 0.1, "reason": "first"})
    cache.write(key, {"pass": True, "score": 0.9, "reason": "second"})
    assert cache.read(key)["reason"] == "second"
    assert cache.read(key, fresh=True) is None
    assert not list((tmp_path / "verdicts").glob("*.tmp"))
