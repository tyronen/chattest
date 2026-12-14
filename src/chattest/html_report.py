"""Generate a self-contained single-file HTML report for browsing models and prompts."""

from __future__ import annotations

import json
from pathlib import Path

from inspect_ai.log import read_eval_log

from .catalog import JudgeSpec
from .manifest import score_log_path


def read_prompts_and_answers(root: Path, judges: list[JudgeSpec]) -> dict[tuple[str, str], tuple[str, str]]:
    """Read (prompt, answer) for each (model, topic) from the first available score log."""
    texts: dict[tuple[str, str], tuple[str, str]] = {}
    for judge in judges:
        path = score_log_path(root, judge)
        if not path.exists():
            continue
        log = read_eval_log(path)
        for sample in log.samples or []:
            meta = sample.metadata or {}
            model = meta.get("model")
            topic = meta.get("topic")
            if not model or not topic or (model, topic) in texts:
                continue
            prompt = str(meta.get("prompt") or "")
            answer = str(sample.output.completion or "") if sample.output else ""
            texts[(model, topic)] = (prompt, answer)
        if texts:
            break
    return texts


def _cost(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _pareto_frontier(models_data: list[dict]) -> list[dict]:
    """Models no other model beats on both pass rate and effective cost."""
    frontier = []
    for model in models_data:
        if model["cost"] is None:
            continue
        dominated = any(
            other["cost"] is not None
            and other["mean_pass"] >= model["mean_pass"]
            and other["cost"] <= model["cost"]
            and (other["mean_pass"] > model["mean_pass"] or other["cost"] < model["cost"])
            for other in models_data
        )
        if not dominated:
            frontier.append(model)
    return sorted(frontier, key=lambda m: (m["cost"], -m["mean_pass"], m["id"]))


def _build_payload(
    reports: list[tuple[JudgeSpec, list[dict]]],
    texts: dict[tuple[str, str], tuple[str, str]],
    prices: dict[str, str] | None = None,
) -> dict:
    prices = prices or {}
    # Aggregate pass & score per (model, topic) across judges
    cell_passes: dict[tuple[str, str], list[int]] = {}
    cell_scores: dict[tuple[str, str], list[float]] = {}
    models_set: set[str] = set()
    topics_set: set[str] = set()

    for _, rows in reports:
        for row in rows:
            model = row.get("model")
            topic = row.get("topic")
            if not model or not topic:
                continue
            models_set.add(model)
            topics_set.add(topic)
            key = (model, topic)
            cell_passes.setdefault(key, []).append(1 if row.get("status") == "pass" else 0)
            if "score" in row and row["score"] is not None:
                cell_scores.setdefault(key, []).append(float(row["score"]))

    prompts: dict[str, str] = {}
    for (_, topic), (prompt, _) in texts.items():
        if topic not in prompts and prompt:
            prompts[topic] = prompt

    models_data = []
    for model in sorted(models_set):
        model_passes = [
            sum(cell_passes[(model, t)]) / len(cell_passes[(model, t)])
            for t in topics_set
            if (model, t) in cell_passes
        ]
        model_scores = [
            sum(cell_scores[(model, t)]) / len(cell_scores[(model, t)])
            for t in topics_set
            if (model, t) in cell_scores
        ]
        models_data.append(
            {
                "id": model,
                "mean_pass": sum(model_passes) / len(model_passes) if model_passes else 0.0,
                "mean_score": sum(model_scores) / len(model_scores) if model_scores else 0.0,
                "cost": _cost(prices.get(model)),
            }
        )
    models_data.sort(key=lambda m: (-m["mean_pass"], -m["mean_score"], m["id"]))

    topics_data = []
    for topic in sorted(topics_set):
        topic_passes = [
            sum(cell_passes[(m, topic)]) / len(cell_passes[(m, topic)])
            for m in models_set
            if (m, topic) in cell_passes
        ]
        topic_scores = [
            sum(cell_scores[(m, topic)]) / len(cell_scores[(m, topic)])
            for m in models_set
            if (m, topic) in cell_scores
        ]
        topics_data.append(
            {
                "id": topic,
                "prompt": prompts.get(topic, ""),
                "mean_pass": sum(topic_passes) / len(topic_passes) if topic_passes else 0.0,
                "mean_score": sum(topic_scores) / len(topic_scores) if topic_scores else 0.0,
            }
        )

    entries = {}
    for model in models_set:
        for topic in topics_set:
            key = (model, topic)
            if key not in cell_passes and key not in texts:
                continue
            p_list = cell_passes.get(key, [])
            s_list = cell_scores.get(key, [])
            _, answer = texts.get(key, ("", ""))
            entries[f"{model}::{topic}"] = {
                "model": model,
                "topic": topic,
                "pass_count": sum(p_list),
                "judge_count": len(p_list),
                "pass_rate": sum(p_list) / len(p_list) if p_list else 0.0,
                "mean_score": sum(s_list) / len(s_list) if s_list else 0.0,
                "answer": answer,
            }

    return {
        "models": models_data,
        "topics": topics_data,
        "entries": entries,
        "pareto": _pareto_frontier(models_data),
    }


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Chattest Report</title>
<style>
  :root {
    --bg: #fafafa;
    --card: #ffffff;
    --text: #1a1a1a;
    --muted: #666;
    --border: #e2e2e2;
    --accent: #0b57d0;
    --pass-bg: #e6f4ea;
    --pass-fg: #137333;
    --fail-bg: #fce8e6;
    --fail-fg: #c5221f;
  }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    margin: 0;
    padding: 24px;
    line-height: 1.5;
  }
  .container { max-width: 1100px; margin: 0 auto; }
  h1, h2, h3 { margin-top: 0; }
  a { color: var(--accent); text-decoration: none; cursor: pointer; }
  a:hover { text-decoration: underline; }
  .tables { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
  @media (max-width: 800px) { .tables { grid-template-columns: 1fr; } }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 20px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { font-weight: 600; color: var(--muted); }
  th.sortable { cursor: pointer; user-select: none; }
  th.sortable:hover { color: var(--text); }
  th.sortable .arrow { font-size: 11px; margin-left: 4px; opacity: 0.75; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  .back { display: inline-block; margin-bottom: 16px; font-weight: 500; }
  .meta { color: var(--muted); font-size: 13px; margin-bottom: 8px; }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 12px;
    font-size: 12px;
    font-weight: 600;
  }
  .badge.pass { background: var(--pass-bg); color: var(--pass-fg); }
  .badge.fail { background: var(--fail-bg); color: var(--fail-fg); }
  pre.text {
    white-space: pre-wrap;
    word-wrap: break-word;
    font-family: inherit;
    margin: 8px 0 0 0;
    background: #f6f8fa;
    padding: 12px;
    border-radius: 6px;
    border: 1px solid var(--border);
  }
  .md {
    margin: 8px 0 0 0;
    background: #f6f8fa;
    padding: 12px 16px;
    border-radius: 6px;
    border: 1px solid var(--border);
  }
  .md > :first-child { margin-top: 0; }
  .md > :last-child { margin-bottom: 0; }
  .md pre {
    background: #eef1f4;
    padding: 10px 12px;
    border-radius: 6px;
    overflow-x: auto;
    font-size: 13px;
  }
  .md code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.9em;
    background: #eef1f4;
    padding: 1px 4px;
    border-radius: 4px;
  }
  .md pre code { background: none; padding: 0; font-size: inherit; }
  .md blockquote {
    margin: 8px 0;
    padding: 4px 12px;
    border-left: 3px solid #cbd5e1;
    color: var(--muted);
  }
  .md ul, .md ol { padding-left: 22px; margin: 8px 0; }
  .md h1, .md h2, .md h3, .md h4 { margin: 14px 0 6px 0; }
  .md hr { border: none; border-top: 1px solid var(--border); margin: 12px 0; }
  .md table { width: auto; margin: 10px 0; border-collapse: collapse; background: #fff; }
  .md th, .md td { border: 1px solid var(--border); padding: 6px 10px; }
  .md th { background: #f1f5f9; color: var(--text); }
  .prompt-box { border-left: 3px solid var(--accent); padding-left: 12px; margin-bottom: 12px; }
</style>
</head>
<body>
<div class="container">
  <div id="app"></div>
</div>
<script>
const DATA = __PAYLOAD__;

function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderInline(text) {
  const codeSpans = [];
  let s = text.replace(/`([^`]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code>${esc(code)}</code>`);
    return `\x00CODE${idx}\x00`;
  });
  s = esc(s);
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/__([^_]+)__/g, "<strong>$1</strong>");
  s = s.replace(/(^|[^\w*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
  s = s.replace(/(^|[^\w_])_([^_\n]+)_(?!_)/g, "$1<em>$2</em>");
  return s.replace(/\x00CODE(\d+)\x00/g, (_, idx) => codeSpans[Number(idx)]);
}

function renderMarkdown(md) {
  const lines = String(md).replace(/\r\n?/g, "\n").split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    const fence = line.match(/^```(.*)$/);
    if (fence) {
      const code = [];
      i++;
      while (i < lines.length && !lines[i].startsWith("```")) {
        code.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      out.push(`<pre><code>${esc(code.join("\n"))}</code></pre>`);
      continue;
    }
    if (!line.trim()) { i++; continue; }
    if (/^(-{3,}|\*{3,}|_{3,})\s*$/.test(line)) { out.push("<hr>"); i++; continue; }
    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const lvl = heading[1].length;
      out.push(`<h${lvl}>${renderInline(heading[2])}</h${lvl}>`);
      i++;
      continue;
    }
    if (line.startsWith(">")) {
      const quote = [];
      while (i < lines.length && lines[i].startsWith(">")) {
        quote.push(lines[i].replace(/^>\s?/, ""));
        i++;
      }
      out.push(`<blockquote>${renderMarkdown(quote.join("\n"))}</blockquote>`);
      continue;
    }
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*[-*+]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(lines[i + 1])
    ) {
      const parseRow = r => r.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => renderInline(c.trim()));
      const headers = parseRow(line).map(c => `<th>${c}</th>`).join("");
      i += 2;
      const body = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        const cells = parseRow(lines[i]).map(c => `<td>${c}</td>`).join("");
        body.push(`<tr>${cells}</tr>`);
        i++;
      }
      out.push(`<table><thead><tr>${headers}</tr></thead><tbody>${body.join("")}</tbody></table>`);
      continue;
    }
    const para = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(```|#{1,6}\s|>|\s*[-*+]\s|\s*\d+\.\s|(-{3,}|\*{3,}|_{3,})\s*$)/.test(lines[i])
    ) {
      para.push(lines[i]);
      i++;
    }
    out.push(`<p>${renderInline(para.join("\n")).replace(/\n/g, "<br>")}</p>`);
  }
  return out.join("");
}

function pct(x) { return (x * 100).toFixed(1) + "%"; }
function num(x) { return x.toFixed(3); }
function cost(x) { return x == null ? "&mdash;" : "$" + x.toFixed(3); }

function badge(entry) {
  const cls = entry.pass_rate >= 0.5 ? "pass" : "fail";
  return `<span class="badge ${cls}">${entry.pass_count}/${entry.judge_count} pass · ${num(entry.mean_score)}</span>`;
}

const sortState = {
  models: { key: "mean_pass", dir: -1 },
  prompts: { key: "id", dir: 1 },
};

function sortRows(rows, key, dir) {
  return [...rows].sort((a, b) => {
    const va = a[key], vb = b[key];
    if (va == null && vb == null) return a.id.localeCompare(b.id);
    if (va == null) return 1;
    if (vb == null) return -1;
    if (typeof va === "string") return dir * va.localeCompare(vb);
    return dir * (va - vb) || a.id.localeCompare(b.id);
  });
}

function thHtml(table, key, label, isNum) {
  const st = sortState[table];
  const arrow = st.key === key ? (st.dir === 1 ? "&#9650;" : "&#9660;") : "";
  const cls = isNum ? "sortable num" : "sortable";
  return `<th class="${cls}" onclick="toggleSort('${table}', '${key}')">${label}<span class="arrow">${arrow}</span></th>`;
}

function toggleSort(table, key) {
  const st = sortState[table];
  if (st.key === key) {
    st.dir *= -1;
  } else {
    st.key = key;
    st.dir = key === "id" ? 1 : -1;
  }
  render();
}

function renderIndex() {
  const models = sortRows(DATA.models, sortState.models.key, sortState.models.dir);
  const modelRows = models.map(m => `
    <tr>
      <td><a href="#model/${encodeURIComponent(m.id)}">${esc(m.id)}</a></td>
      <td class="num">${pct(m.mean_pass)}</td>
      <td class="num">${cost(m.cost)}</td>
      <td class="num">${num(m.mean_score)}</td>
    </tr>
  `).join("");

  const paretoRows = (DATA.pareto || []).map(m => `
    <tr>
      <td><a href="#model/${encodeURIComponent(m.id)}">${esc(m.id)}</a></td>
      <td class="num">${pct(m.mean_pass)}</td>
      <td class="num">${cost(m.cost)}</td>
    </tr>
  `).join("");

  const topics = sortRows(DATA.topics, sortState.prompts.key, sortState.prompts.dir);
  const topicRows = topics.map(t => `
    <tr>
      <td><a href="#prompt/${encodeURIComponent(t.id)}">${esc(t.id)}</a></td>
      <td class="num">${pct(t.mean_pass)}</td>
      <td class="num">${num(t.mean_score)}</td>
    </tr>
  `).join("");

  return `
    <h1>Chattest Report</h1>
    <div class="tables">
      <div class="card">
        <h2>Models (${DATA.models.length})</h2>
        <div class="meta">
          Effective chat cost: USD per million tokens at a 3.48:1 input/output ratio
          with 53.9% cache hits.
        </div>
        <table>
          <thead><tr>
            ${thHtml("models", "id", "Model", false)}
            ${thHtml("models", "mean_pass", "Pass", true)}
            ${thHtml("models", "cost", "Cost", true)}
            ${thHtml("models", "mean_score", "Score", true)}
          </tr></thead>
          <tbody>${modelRows}</tbody>
        </table>
      </div>
      <div class="card">
        <h2>Prompts (${DATA.topics.length})</h2>
        <table>
          <thead><tr>${thHtml("prompts", "id", "Prompt", false)}${thHtml("prompts", "mean_pass", "Pass", true)}${thHtml("prompts", "mean_score", "Score", true)}</tr></thead>
          <tbody>${topicRows}</tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h2>Pareto frontier (${(DATA.pareto || []).length})</h2>
      <div class="meta">Models no other model beats on both pass rate and effective chat cost, cheapest first.</div>
      <table>
        <thead><tr><th>Model</th><th class="num">Pass</th><th class="num">Cost</th></tr></thead>
        <tbody>${paretoRows}</tbody>
      </table>
    </div>
  `;
}

function renderModel(modelId) {
  const topics = [...DATA.topics].sort((a, b) => a.id.localeCompare(b.id));
  const cards = topics.map(t => {
    const entry = DATA.entries[`${modelId}::${t.id}`];
    const b = entry ? badge(entry) : "";
    const ans = entry ? entry.answer : "(no answer)";
    return `
      <div class="card">
        <h3>${esc(t.id)} ${b}</h3>
        <div class="prompt-box">
          <div class="meta">User message</div>
          <pre class="text">${esc(t.prompt)}</pre>
        </div>
        <div class="meta">Answer</div>
        <div class="md">${renderMarkdown(ans)}</div>
      </div>
    `;
  }).join("");

  return `
    <a class="back" href="#">&larr; Back to index</a>
    <h1>${esc(modelId)}</h1>
    ${cards}
  `;
}

function renderPrompt(topicId) {
  const topic = DATA.topics.find(t => t.id === topicId);
  const promptText = topic ? topic.prompt : "";
  const entries = DATA.models
    .map(m => DATA.entries[`${m.id}::${topicId}`])
    .filter(Boolean)
    .sort((a, b) => (b.pass_rate - a.pass_rate) || (b.mean_score - a.mean_score) || a.model.localeCompare(b.model));

  const cards = entries.map(e => `
    <div class="card">
      <h3><a href="#model/${encodeURIComponent(e.model)}">${esc(e.model)}</a> ${badge(e)}</h3>
      <div class="md">${renderMarkdown(e.answer)}</div>
    </div>
  `).join("");

  return `
    <a class="back" href="#">&larr; Back to index</a>
    <h1>${esc(topicId)}</h1>
    <div class="card">
      <div class="meta">User message</div>
      <pre class="text">${esc(promptText)}</pre>
    </div>
    ${cards}
  `;
}

function render() {
  const hash = window.location.hash || "";
  const app = document.getElementById("app");
  if (hash.startsWith("#model/")) {
    app.innerHTML = renderModel(decodeURIComponent(hash.slice(7)));
  } else if (hash.startsWith("#prompt/")) {
    app.innerHTML = renderPrompt(decodeURIComponent(hash.slice(8)));
  } else {
    app.innerHTML = renderIndex();
  }
  window.scrollTo(0, 0);
}

window.addEventListener("hashchange", render);
render();
</script>
</body>
</html>
"""


def write_html_report(
    output: Path,
    reports: list[tuple[JudgeSpec, list[dict]]],
    texts: dict[tuple[str, str], tuple[str, str]],
    prices: dict[str, str] | None = None,
) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    payload = _build_payload(reports, texts, prices)
    # Escape </script> if present inside model outputs
    serialized = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    page = _HTML_TEMPLATE.replace("__PAYLOAD__", serialized)
    path = output / "report.html"
    path.write_text(page, encoding="utf-8")
    return path
