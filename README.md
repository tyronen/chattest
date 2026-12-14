# Chat Test

Generate and judge OpenRouter chat responses with a native [inspect-ai](https://inspect.aisi.org.uk/) pipeline. You specify a system prompt, sample user messages, evaluation criteria, and models. The tool does the rest.

## Setup

```sh
uv sync
export OPENROUTER_API_KEY='your-key'
```

## Input files

| Name               | Format                                                                                                                                                                                                                                            |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `models.txt`       | OpenRouter IDs of the models to be evaluated, one per line. Batch models are **not** supported.                                                                                                                                                   |
| `system-prompt.md` | System prompt used by all conversations                                                                                                                                                                                                           |
| `user-messages.md` | The user messages you will test on. Use the following format:<br><br># title of a case (avoid spaces)<br>A user message the assistant will respond to<br><br># title of the next case<br>Another user message etc.                                |
| `judges.txt`       | OpenRouter IDs of the models doing the judging, one per line. Batch models **are** supported.                                                                                                                                                     |
| `criteria.md`      | The judging criteria to be used. As many as you wish. Each should have a passing criteria. Use the following format:<br><br>### subtitle of a criterion<br>Judge whether the response...<br>Pass only when...<br><br>### next subtitle<br>... etc |

Candidates always receive OpenRouter's `web_search`, `web_fetch`, and `datetime` server tools. Generation is synchronous because those tools are not available through the batch API.

## Usage

```sh
uv run chattest generate        # generate answers for models.txt
uv run chattest judge           # judge the existing answer logs
uv run chattest report          # write CSV, JSON, and HTML reports
uv run chattest price           # refresh model-prices.csv
```

`generate` and `judge` accept a list of model IDs to restrict the run. `judge` also accepts `--judge`, `--reasoning`, and `--batch-size`. Judges marked `:batch` in `judges.txt` submit OpenRouter batches and exit; rerun `judge` to poll them, and the score log is written once every verdict is cached. `generate` accepts `--reasoning lowest|default` and `--limit` for a smoke test.

Both phases skip work that is already done: `generate` skips candidates with a complete generation log, and `judge` judges only the generation samples its score log does not contain yet, keeping the existing verdicts. Adding models to `models.txt` and rerunning `generate` then `judge` therefore fills in just the new models. Use `--force` to run them again anyway; it also disables the answer or verdict cache so the work is actually redone. Rerun with `--force` after changing `system-prompt.md`, `user-messages.md`, or `criteria.md`.

Both commands accept `--dry-run`, which reports what would run without calling any API:

```sh
uv run chattest generate --dry-run   # candidates that would be generated
uv run chattest judge --dry-run      # cached verdicts vs judgments still needed
```

Generation can still be free when its answers are already in the local cache; the dry run reports any candidate that would run so you can decide whether to proceed.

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
- `evaluation-results/report.html` is a self-contained single-file HTML report for browsing models and prompts.
- `evaluation-results/model-prices.csv` lists standard-context prices and an effective price per million tokens.

Generation answers are cached permanently and scoped to the resolved model version. A judge verdict is cached by judge version, reasoning effort, criteria, schema, prompt, and exact answer, so re-running a judge costs nothing when the inputs are unchanged.

Requests send OpenRouter attribution headers so usage appears as `chattest` instead of an unknown app. The default referer is `https://localhost/chattest`; set `CHATTEST_OPENROUTER_REFERER` to your own app URL if you have one.

The batch API offers a discount on some judges and needs a positive OpenRouter balance. Batch results are retained by OpenRouter for 30 days.

## Tests

```sh
uv run pytest
uv run ruff check src tests
```

The tests are offline and use `mockllm` or temporary files; they do not call cost-bearing APIs.
