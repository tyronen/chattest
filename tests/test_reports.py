from __future__ import annotations

import csv
import json
import re

import pytest

from chattest.catalog import JudgeSpec
from chattest.html_report import write_html_report
from chattest.reports import judge_efforts, read_effective_prices, write_aggregate, write_report


def judge(name: str, effort: str = "low") -> JudgeSpec:
    return JudgeSpec(requested=name, slug=name, version=f"{name}-v1", effort=effort)


def row(model: str, topic: str, status: str, score: float, cost: float = 0.01) -> dict:
    return {
        "model": model,
        "model_version": f"{model}-v1",
        "topic": topic,
        "reasoning_level": "low",
        "reasoning": {"effort": "low"},
        "status": status,
        "pass": status == "pass",
        "score": score,
        "reason": f"{status} reason",
        "latency_seconds": 2.0,
        "judge_reasoning": "low",
        "judge_reasoning_source": "request",
        "response_usage": {"total_cost": cost},
        "judge_usage": {"total_cost": 0.02},
        "generation_id": "gen-1",
        "verdict_source": "live",
    }


def test_writes_json_and_csv_report(tmp_path):
    results = [
        row("lab/one", "First", "pass", 0.8),
        row("lab/one", "Second", "fail", 0.4),
    ]
    write_report(tmp_path, tmp_path, judge("judge/model"), "lowest", results)

    report = json.loads((tmp_path / "results-judge-model-low.json").read_text())
    assert report["judge"] == "judge/model"
    assert report["judge_backend"] == "openrouter"
    assert report["candidate_reasoning_mode"] == "lowest"
    assert report["judge_reasoning_used"] == ["low"]
    assert report["summary"]["lab/one"]["passed"] == 1
    assert report["summary"]["lab/one"]["judged"] == 2
    assert report["summary"]["lab/one"]["mean_score"] == pytest.approx(0.6)

    with (tmp_path / "results-judge-model-low.csv").open(newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0] == [
        "Model",
        "Candidate reasoning",
        "Message",
        "Judge reasoning",
        "Result",
        "Score",
        "Latency (s)",
        "Reason",
    ]
    assert rows[1][:6] == ["lab/one", "low", "First", "low", "pass", "0.800"]
    assert rows[2][:6] == ["lab/one", "low", "Second", "low", "fail", "0.400"]


def test_writes_aggregate_with_mean_pass_and_score(tmp_path):
    first = [row("lab/one", "First", "pass", 0.8), row("lab/one", "Second", "fail", 0.4)]
    second = [row("lab/one", "First", "pass", 0.9), row("lab/one", "Second", "pass", 0.7)]
    write_aggregate(tmp_path, [(judge("judge/one"), first), (judge("judge/two"), second)])

    with (tmp_path / "results.csv").open(newline="") as file:
        rows = list(csv.reader(file))
    assert rows[0] == [
        "model version",
        "candidate reasoning",
        "one pass",
        "two pass",
        "mean pass",
        "one score",
        "two score",
        "mean score",
    ]
    assert rows[1] == ["lab/one-v1", "low", "1", "2", "1.5", "0.600", "0.800", "0.700"]


def test_reads_effective_prices_and_judge_efforts(tmp_path):
    (tmp_path / "prices.csv").write_text(
        "model version,effective price (USD/MTok)\nlab/one-v1,0.42\n", encoding="utf-8"
    )
    assert read_effective_prices(tmp_path / "prices.csv") == {"lab/one-v1": "0.42"}
    assert read_effective_prices(tmp_path / "missing.csv") == {}
    results = [
        row("lab/one", "First", "pass", 0.8),
        dict(row("lab/one", "Second", "pass", 0.8), judge_reasoning="high"),
    ]
    assert judge_efforts(results) == ["high", "low"]


def test_writes_self_contained_html_report(tmp_path):
    first = [row("lab/one", "B-topic", "pass", 0.8), row("lab/one", "A-topic", "fail", 0.4)]
    texts = {
        ("lab/one", "A-topic"): ("Prompt A", "Answer A"),
        ("lab/one", "B-topic"): ("Prompt B", "Answer B"),
    }
    path = write_html_report(tmp_path, [(judge("judge/one"), first)], texts)
    content = path.read_text(encoding="utf-8")
    assert path == tmp_path / "report.html"
    assert "lab/one" in content
    assert "Prompt A" in content
    assert "Answer B" in content


def test_html_report_adds_cost_column_and_pareto_frontier(tmp_path):
    results = [
        row("lab/cheap", "T", "pass", 0.6),
        row("lab/dear", "T", "pass", 0.6),
        row("lab/mid", "T", "fail", 0.2),
    ]
    texts = {("lab/cheap", "T"): ("Prompt", "Answer")}
    prices = {"lab/cheap": "0.10000000", "lab/dear": "1.00000000", "lab/mid": "0.05000000"}
    path = write_html_report(tmp_path, [(judge("judge/one"), results)], texts, prices)
    payload = json.loads(
        re.search(r"const DATA = (\{.*?\});\n", path.read_text(encoding="utf-8"), re.S).group(1)
    )
    costs = {model["id"]: model["cost"] for model in payload["models"]}
    assert costs == {"lab/cheap": 0.1, "lab/dear": 1.0, "lab/mid": 0.05}
    assert [model["id"] for model in payload["pareto"]] == ["lab/mid", "lab/cheap"]
