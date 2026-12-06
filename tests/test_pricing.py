from __future__ import annotations

import csv
from io import StringIO

from chattest.pricing import _results_with_prices, price_report


def test_price_report_uses_cached_share_and_token_ratio():
    catalog = {
        "lab/model": {
            "id": "lab/model",
            "canonical_slug": "lab/model-v1",
            "pricing": {"prompt": "0.000001", "input_cache_read": "0.0000001", "completion": "0.000002"},
        }
    }
    text, prices = price_report(["lab/model"], catalog)
    rows = list(csv.DictReader(StringIO(text)))
    assert prices == {"lab/model-v1": "0.83915764"}
    assert rows[0]["model version"] == "lab/model-v1"
    assert rows[0]["input (USD/MTok)"] == "1.000000"
    assert rows[0]["cached input (USD/MTok)"] == "0.1000000"
    assert rows[0]["output (USD/MTok)"] == "2.000000"
    assert rows[0][list(rows[0])[-1]] == "0.83915764"


def test_results_with_prices_appends_the_column_and_matches_versions(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("model version,candidate reasoning\nlab/model-v1,low\nother/model-v1,low\n")
    text, matched = _results_with_prices(path, {"lab/model-v1": "0.42"})
    rows = list(csv.DictReader(StringIO(text)))
    assert matched == 1
    assert rows[0]["effective price (USD/MTok)"] == "0.42"
    assert rows[1]["effective price (USD/MTok)"] == ""
