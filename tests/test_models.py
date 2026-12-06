from __future__ import annotations

from chattest.attribution import DEFAULT_REFERER, REFERER_ENV, openrouter_headers
from chattest.batch import batch_headers
from chattest.catalog import JudgeSpec, ResolvedModel
from chattest.models import candidate_model, judge_config


def test_attribution_headers_default_and_override(monkeypatch):
    monkeypatch.delenv(REFERER_ENV, raising=False)
    assert openrouter_headers() == {
        "X-OpenRouter-Title": "chattest",
        "X-Title": "chattest",
        "HTTP-Referer": DEFAULT_REFERER,
    }
    monkeypatch.setenv(REFERER_ENV, "https://example.com/chattest")
    assert openrouter_headers()["HTTP-Referer"] == "https://example.com/chattest"
    monkeypatch.setenv(REFERER_ENV, "  ")
    assert "HTTP-Referer" not in openrouter_headers()


def test_candidate_and_judge_models_carry_attribution(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    candidate = ResolvedModel(
        requested="lab/model",
        slug="lab/model",
        version="lab/model-v1",
        reasoning_label="low",
        reasoning={"effort": "low"},
    )
    assert candidate_model(candidate).config.extra_headers["X-OpenRouter-Title"] == "chattest"

    judge = JudgeSpec(requested="judge/model", slug="judge/model", version="judge/model-v1", effort="low")
    config = judge_config(judge)
    assert config.extra_headers["X-OpenRouter-Title"] == "chattest"
    assert config.extra_headers["HTTP-Referer"]


def test_batch_http_headers_carry_attribution(monkeypatch):
    monkeypatch.setenv(REFERER_ENV, "https://example.com/chattest")
    headers = batch_headers("secret")
    assert headers["Authorization"] == "Bearer secret"
    assert headers["X-OpenRouter-Title"] == "chattest"
    assert headers["HTTP-Referer"] == "https://example.com/chattest"
