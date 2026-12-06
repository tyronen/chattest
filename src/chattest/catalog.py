"""Resolve OpenRouter model IDs and their reasoning settings from the catalog."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .inputs import ModelEntry

API = "https://openrouter.ai/api/v1"
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Xiaomi documents these MiMo releases as binary, with thinking enabled by default.
BINARY_DEFAULTS = {"xiaomi/mimo-v2.6-flash-20260921": "on", "xiaomi/mimo-v2.6-pro-20260921": "on"}


@dataclass(frozen=True)
class ResolvedModel:
    requested: str
    slug: str
    version: str
    reasoning_label: str
    reasoning: dict | None = None
    default_reasoning_level: str | None = None
    default_reasoning_source: str = "catalog-default"
    batch: bool = False


@dataclass(frozen=True)
class JudgeSpec:
    requested: str
    slug: str
    version: str
    effort: str
    batch: bool = False
    reasoning_label: str = "lowest"
    default_effort: str | None = None

    @property
    def report_stem(self) -> str:
        safe = self.requested.replace("/", "-").replace("~", "")
        return f"results-{safe}-{self.effort}"


def api_json(url: str, api_key: str, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    try:
        with urlopen(Request(url, headers=headers), timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Connection failed: {exc.reason}") from exc


def fetch_catalog(api_key: str, timeout: float = 60, catalog_path: Path | None = None) -> dict:
    if catalog_path is not None:
        return json.loads(catalog_path.read_text(encoding="utf-8"))
    key = api_key or os.environ.get("OPENROUTER_API_KEY", "").strip()
    return api_json(API + "/models", key, timeout)


def model_catalog(data: dict) -> dict[str, dict]:
    return {row[key]: row for row in data["data"] for key in ("id", "canonical_slug") if row.get(key)}


def binary_reasoning(metadata: dict) -> bool:
    return (
        metadata.get("mandatory") is False
        and "supported_efforts" not in metadata
        and not metadata.get("supports_max_tokens")
    )


def reasoning_setting(row: dict, mode: str) -> tuple[str, dict | None]:
    if mode == "default":
        return "provider-default", None
    metadata = row.get("reasoning")
    if metadata is None:
        if "reasoning" in row.get("supported_parameters", []):
            return "provider-default (effort unavailable)", None
        return "fixed (no reasoning control)", None
    supported = metadata.get("supported_efforts", ())
    if supported is None:  # The catalog uses null for all gateway effort values.
        supported = EFFORTS
    for level in EFFORTS:
        if level in supported and (level != "none" or not metadata.get("mandatory")):
            return level, {"effort": level}
    if metadata.get("mandatory") is False and not supported:
        return ("off" if binary_reasoning(metadata) else "none"), {"enabled": False}
    if metadata.get("supports_max_tokens") and not supported:
        # OpenRouter translates effort into a budget for budget-only models.
        return "minimal", {"effort": "minimal"}
    return "provider-default (effort unavailable)", None


def provider_default_reasoning(row: dict) -> tuple[str | None, str | None]:
    metadata = row.get("reasoning") or {}
    effort = metadata.get("default_effort")
    if metadata.get("default_enabled") is False or effort == "none":
        return ("off" if binary_reasoning(metadata) else "none"), "catalog-default"
    if binary_reasoning(metadata) and (metadata.get("default_enabled") is True or effort in EFFORTS):
        return "on", "catalog-default"
    if effort in EFFORTS:
        return effort, "catalog-default"
    documented = BINARY_DEFAULTS.get(row.get("canonical_slug"))
    if documented is not None:
        return documented, "vendor-default"
    if metadata.get("default_enabled") is True or metadata.get("mandatory") is True:
        label = "on (default budget)" if metadata.get("supports_max_tokens") else "enabled (effort unspecified)"
        return label, "catalog-default"
    return None, None


def _catalog_row(catalog: dict, model_id: str) -> dict:
    row = catalog.get(model_id)
    if row is None:
        raise ValueError(f"{model_id} is missing from the OpenRouter catalog")
    if model_id.startswith("~"):
        target = (row.get("alias_target") or {}).get("slug")
        if target not in catalog:
            raise ValueError(f"Could not resolve the concrete model behind {model_id}")
        row = catalog[target]
    return row


def resolve_model(catalog: dict, model_id: str, mode: str, *, batch: bool = False) -> ResolvedModel:
    row = _catalog_row(catalog, model_id)
    label, setting = reasoning_setting(row, mode)
    default, source = provider_default_reasoning(row)
    return ResolvedModel(
        requested=model_id,
        slug=row["id"],
        version=row.get("canonical_slug") or row["id"],
        reasoning_label=label,
        reasoning=setting,
        default_reasoning_level=default,
        default_reasoning_source=source or "catalog-default",
        batch=batch,
    )


def resolve_judge(catalog: dict, entry: ModelEntry, reasoning: str = "lowest") -> JudgeSpec:
    model = resolve_model(catalog, entry.model_id, reasoning if reasoning in ("lowest", "default") else "lowest",
                          batch=entry.batch)
    if reasoning not in ("lowest", "default"):
        row = _catalog_row(catalog, entry.model_id)
        supported = (row.get("reasoning") or {}).get("supported_efforts")
        if supported is None:
            supported = EFFORTS
        if reasoning not in supported:
            raise ValueError(f"{entry.model_id} does not support reasoning effort {reasoning!r}")
        model = replace(model, reasoning_label=reasoning, reasoning={"effort": reasoning})
    effort = (
        "none"
        if model.reasoning == {"enabled": False}
        else (model.reasoning or {}).get("effort", "provider-default")
    )
    return JudgeSpec(
        requested=entry.model_id,
        slug=model.slug,
        version=model.version,
        effort=effort,
        batch=entry.batch,
        reasoning_label=model.reasoning_label,
        default_effort=model.default_reasoning_level,
    )
