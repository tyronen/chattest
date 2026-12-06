from __future__ import annotations

import json

from chattest.catalog import JudgeSpec
from chattest.legacy import seed_verdicts
from chattest.scorers import VerdictCache


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_seeds_legacy_verdicts_using_the_full_prompt(tmp_path):
    (tmp_path / "user-messages.md").write_text("# Case title\n\nThe full user prompt.\n", encoding="utf-8")
    write_json(tmp_path / "responses" / "cache" / "answer.json", {"answer": "A saved answer."})
    write_json(
        tmp_path / "evaluation-results" / "results-judge-low.json",
        {
            "judge_backend": "openrouter",
            "judge_version": "judge/model-v1",
            "judge_reasoning": "low",
            "results": [
                {
                    "topic": "Case title",
                    "status": "pass",
                    "pass": True,
                    "score": 0.73,
                    "reason": "Legacy reason.",
                    "response_file": "responses/cache/answer.json",
                    "usage": {"cost": 0.01},
                    "generation_id": "gen-1",
                    "judge_reasoning": "low",
                    "judge_reasoning_source": "request",
                }
            ],
        },
    )
    spec = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low")
    cache = VerdictCache(tmp_path / "logs" / "verdicts")

    assert seed_verdicts(tmp_path, spec, cache) == 1
    seeded = cache.read(cache.key(spec, "The full user prompt.", "A saved answer."))
    assert seeded["source"] == "legacy"
    assert seeded["score"] == 0.73
    assert seeded["pass"] is True
    assert cache.read(cache.key(spec, "Case title", "A saved answer.")) is None


def test_ignores_non_openrouter_or_mismatched_reports(tmp_path):
    (tmp_path / "user-messages.md").write_text("# Case\nPrompt\n", encoding="utf-8")
    write_json(tmp_path / "responses" / "cache" / "answer.json", {"answer": "Answer"})
    base = {
        "judge_version": "judge/model-v1",
        "judge_reasoning": "low",
        "results": [
            {
                "topic": "Case",
                "status": "pass",
                "pass": True,
                "score": 0.8,
                "reason": "ok",
                "response_file": "responses/cache/answer.json",
            }
        ],
    }
    write_json(
        tmp_path / "evaluation-results" / "results-codex.json",
        dict(base, judge_backend="codex"),
    )
    write_json(
        tmp_path / "evaluation-results" / "results-high.json",
        dict(base, judge_backend="openrouter", judge_reasoning="high"),
    )
    spec = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low")
    cache = VerdictCache(tmp_path / "logs" / "verdicts")

    assert seed_verdicts(tmp_path, spec, cache) == 0
