# Conversation evaluation

Generate and judge OpenRouter chat responses with a native [inspect-ai](https://inspect.aisi.org.uk/) pipeline.

## Setup

```sh
uv sync
export OPENROUTER_API_KEY='your-key'
```

## Inputs

- `models.txt` lists candidate OpenRouter model IDs, one per line. Blank lines, comments, and duplicates are ignored.
- `system-prompt.md` supplies the shared system prompt.
- `user-messages.md` holds the cases. Each H1 is a case title; its body is the user message.
- `judges.txt` lists judge model IDs, one per line. Add a `:batch` suffix to use OpenRouter's batch API for that judge.

Candidates always receive OpenRouter's `web_search`, `web_fetch`, and `datetime` server tools. Generation is synchronous because those tools are not available through the batch API.

## Usage

```sh
uv run chattest import          # replay answers from responses/cache, no API calls
uv run chattest generate        # generate answers for models.txt
uv run chattest judge           # judge the existing answer logs
uv run chattest report          # write CSV and JSON reports
uv run chattest price           # refresh model-prices.csv
uv run chattest answer TITLE MODEL
```

`generate` and `judge` accept a list of model IDs to restrict the run. `judge` also accepts `--judge`, `--reasoning`, `--reuse-legacy`, and `--batch-size`. Judges marked `:batch` in `judges.txt` submit OpenRouter batches and exit; rerun `judge` to poll them, and the score log is written once every verdict is cached. `generate` accepts `--reasoning lowest|default` and `--limit` for a smoke test.

The first run can reuse the previous evaluation:

```sh
uv run chattest import
uv run chattest generate anthropic/claude-sonnet-5   # only the changed version is missing
uv run chattest judge --reuse-legacy
uv run chattest report
```

`import` replays the old `responses/cache` answers into inspect logs at zero API cost. `--reuse-legacy` seeds the verdict cache from matching OpenRouter reports in `evaluation-results`; Codex-era verdicts are not reused.

## Reasoning

By default each candidate and judge uses the lowest reasoning setting the OpenRouter catalog exposes. Named efforts use `none`, `low`, `minimal`, and so on; binary models use `off` and `on`. `generate --reasoning default` leaves reasoning unset. `judge --reasoning default` does the same, and `judge --reasoning LEVEL` requests a specific supported effort.

A judge passes a response only when its JSON verdict says `pass` and its score is at least `0.6`.

## Outputs

- `logs/generations/*.eval` holds one inspect log per candidate, keyed by requested ID and resolved version.
- `logs/scores/*.eval` holds one scored log per judge.
- `logs/verdicts/*.json` is a content-addressed verdict cache.
- `logs/manifest.json` records the runs used to build reports.
- `evaluation-results/results-<judge>-<effort>.csv` and `.json` hold per-judge details, usage, costs, and summaries.
- `evaluation-results/results.csv` combines pass counts and mean scores across judges.
- `evaluation-results/model-prices.csv` lists standard-context prices and an effective price per million tokens.

Generation answers are cached permanently and scoped to the resolved model version. A judge verdict is cached by judge version, reasoning effort, instructions, schema, prompt, and exact answer, so re-running a judge costs nothing when the inputs are unchanged.

Requests send OpenRouter attribution headers so usage appears as `chattest` instead of an unknown app. The default referer is `https://localhost/chattest`; set `CHATTEST_OPENROUTER_REFERER` to your own app URL if you have one.

The batch API offers a discount on some judges and needs a positive OpenRouter balance. Batch results are retained by OpenRouter for 30 days.

## Tests

```sh
uv run pytest
uv run ruff check src tests
```

The tests are offline and use `mockllm` or temporary files; they do not call cost-bearing APIs.
