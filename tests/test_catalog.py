from __future__ import annotations

import pytest

from chattest.catalog import (
    JudgeSpec,
    provider_default_reasoning,
    reasoning_setting,
    resolve_judge,
    resolve_model,
)
from chattest.inputs import ModelEntry
from chattest.legacy import response_key


def catalog(*rows: dict) -> dict:
    return {row["id"]: row for row in rows}


def test_selects_lowest_reasoning_for_each_catalog_shape():
    shapes = (
        ({"supported_efforts": ["max", "low", "none"]}, ("none", {"effort": "none"})),
        ({"mandatory": True, "supported_efforts": ["max", "low", "none"]}, ("low", {"effort": "low"})),
        ({"mandatory": True, "supported_efforts": None}, ("minimal", {"effort": "minimal"})),
        ({"mandatory": False}, ("off", {"enabled": False})),
        ({"mandatory": False, "supports_max_tokens": True}, ("none", {"enabled": False})),
        ({"mandatory": True, "supports_max_tokens": True}, ("minimal", {"effort": "minimal"})),
        ({"mandatory": True}, ("provider-default (effort unavailable)", None)),
    )
    for metadata, expected in shapes:
        row = {"reasoning": metadata}
        assert reasoning_setting(row, "lowest") == expected
        assert reasoning_setting(row, "default") == ("provider-default", None)
    assert reasoning_setting({}, "lowest") == ("fixed (no reasoning control)", None)


def test_binary_models_have_a_documented_on_or_off_default():
    for version in ("xiaomi/mimo-v2.6-flash-20260921", "xiaomi/mimo-v2.6-pro-20260921"):
        row = {"canonical_slug": version, "reasoning": {"mandatory": False}}
        assert provider_default_reasoning(row) == ("on", "vendor-default")
        assert reasoning_setting(row, "lowest") == ("off", {"enabled": False})
    assert provider_default_reasoning({"reasoning": {"mandatory": False, "default_enabled": False}}) == (
        "off",
        "catalog-default",
    )
    assert provider_default_reasoning(
        {"reasoning": {"mandatory": False, "default_enabled": True, "supports_max_tokens": True}}
    ) == ("on (default budget)", "catalog-default")


def test_disabled_reasoning_is_cache_equivalent_to_none():
    disabled = response_key("model", "system", "prompt", {"enabled": False})
    assert disabled == response_key("model", "system", "prompt", {"effort": "none"})
    assert disabled != response_key("model", "system", "prompt", None)


def test_resolve_model_uses_canonical_version_and_alias():
    data = catalog(
        {"id": "lab/model", "canonical_slug": "lab/model-20260101", "reasoning": {"supported_efforts": ["max", "low"]}},
        {"id": "~lab/latest", "alias_target": {"slug": "lab/model"}},
    )
    model = resolve_model(data, "lab/model", "lowest")
    assert (model.requested, model.slug, model.version) == ("lab/model", "lab/model", "lab/model-20260101")
    assert model.reasoning == {"effort": "low"}
    alias = resolve_model(data, "~lab/latest", "lowest")
    assert alias.slug == "lab/model"
    assert alias.version == "lab/model-20260101"


def test_resolve_judge_matches_the_requested_effort_and_rejects_unsupported():
    data = catalog(
        {
            "id": "judge/model",
            "canonical_slug": "judge/model-20260101",
            "reasoning": {"mandatory": True, "supported_efforts": ["max", "high", "low"]},
        }
    )
    entry = ModelEntry("judge/model")
    judge = resolve_judge(data, entry, "lowest")
    assert isinstance(judge, JudgeSpec)
    assert judge.effort == "low"
    assert judge.report_stem == "results-judge-model-low"
    assert resolve_judge(data, entry, "high").effort == "high"
    with pytest.raises(ValueError, match="does not support"):
        resolve_judge(data, entry, "none")


def test_explicit_effort_is_allowed_when_catalog_lists_no_supported_set():
    data = catalog({"id": "judge/model", "reasoning": {"mandatory": True, "supported_efforts": None}})
    assert resolve_judge(data, ModelEntry("judge/model"), "high").effort == "high"


def test_batch_flag_is_carried_on_the_judge():
    data = catalog({"id": "judge/model", "reasoning": {"supported_efforts": ["low"]}})
    judge = resolve_judge(data, ModelEntry("judge/model", batch=True), "lowest")
    assert judge.batch is True
    assert judge.requested == "judge/model"
