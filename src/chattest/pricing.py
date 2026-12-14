"""Refresh OpenRouter model prices and add effective prices to the summary."""

from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
from io import StringIO
from pathlib import Path

from .catalog import fetch_catalog, model_catalog, resolve_model
from .inputs import read_model_entries
from .manifest import load_manifest

CACHE_SHARE = Decimal("0.539")
INPUT_TO_OUTPUT = Decimal("3.48")
PRICING_REPORT = "model-prices.csv"
EFFECTIVE_PRICE_COLUMN = "effective price (USD/MTok)"
PRICE_COLUMNS = (
    "model",
    "model version",
    "input (USD/MTok)",
    "cached input (USD/MTok)",
    "output (USD/MTok)",
    "effective input (USD/MTok)",
    EFFECTIVE_PRICE_COLUMN,
)


def _price_per_million(pricing: dict, field: str, model_id: str) -> Decimal:
    try:
        price = Decimal(str(pricing.get(field)))
    except InvalidOperation as exc:
        raise ValueError(f"{model_id} has no valid OpenRouter {field} price") from exc
    if not price.is_finite() or price < 0:
        raise ValueError(f"{model_id} has no valid OpenRouter {field} price")
    return price * 1_000_000


def price_report(model_ids: list[str], catalog: dict) -> tuple[str, dict[str, str]]:
    report = StringIO(newline="")
    writer = csv.writer(report)
    writer.writerow(PRICE_COLUMNS)
    effective_prices = {}
    for model_id in model_ids:
        model = resolve_model(catalog, model_id, "default")
        pricing = catalog[model.slug].get("pricing") or {}
        input_price = _price_per_million(pricing, "prompt", model_id)
        # Free or otherwise uncached models publish no cache price; they pay the full input rate.
        cached_input = (
            _price_per_million(pricing, "input_cache_read", model_id)
            if pricing.get("input_cache_read") is not None
            else input_price
        )
        output_price = _price_per_million(pricing, "completion", model_id)
        effective_input = CACHE_SHARE * cached_input + (1 - CACHE_SHARE) * input_price
        effective_price = (INPUT_TO_OUTPUT * effective_input + output_price) / (INPUT_TO_OUTPUT + 1)
        effective_prices[model.version] = format(effective_price, ".8f")
        writer.writerow(
            [
                model_id,
                model.version,
                format(input_price, "f"),
                format(cached_input, "f"),
                format(output_price, "f"),
                format(effective_input, "f"),
                effective_prices[model.version],
            ]
        )
    return report.getvalue(), effective_prices


def _results_with_prices(path: Path, prices: dict[str, str]) -> tuple[str, int]:
    report = StringIO(newline="")
    matched = 0
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        columns = list(reader.fieldnames or [])
        if "model version" not in columns:
            raise ValueError(f"{path.name} is missing the model version column")
        if EFFECTIVE_PRICE_COLUMN not in columns:
            columns.append(EFFECTIVE_PRICE_COLUMN)
        writer = csv.DictWriter(report, fieldnames=columns)
        writer.writeheader()
        for row in reader:
            version = row["model version"]
            row[EFFECTIVE_PRICE_COLUMN] = prices.get(version, "")
            matched += version in prices
            writer.writerow(row)
    return report.getvalue(), matched


def _resolvable(catalog: dict, model_id: str) -> bool:
    try:
        resolve_model(catalog, model_id, "default")
    except ValueError:
        return False
    return True


def write_prices(root: Path, catalog: dict | None = None) -> Path:
    model_ids = [entry.model_id for entry in read_model_entries(root / "models.txt")]
    resolved_catalog = catalog if catalog is not None else model_catalog(fetch_catalog(""))
    # The report lists every generated model, including ones dropped from models.txt, so price
    # them too -- but tolerate models the live catalog no longer carries.
    for model_id in load_manifest(root).get("generations", {}):
        if model_id not in model_ids and _resolvable(resolved_catalog, model_id):
            model_ids.append(model_id)
    output = root / "evaluation-results"
    output.mkdir(parents=True, exist_ok=True)
    report, prices = price_report(model_ids, resolved_catalog)
    path = output / PRICING_REPORT
    path.write_text(report, encoding="utf-8")
    results_path = output / "results.csv"
    if results_path.exists():
        updated, matched = _results_with_prices(results_path, prices)
        results_path.write_text(updated, encoding="utf-8")
        print(f"Updated {matched} rows in {results_path}")
    return path
