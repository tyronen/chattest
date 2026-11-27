# Parallel OpenRouter queries

Requires Python 3.9 or later; no third-party packages.

Create `system-prompt.md` containing your system prompt and `models.txt` containing one OpenRouter model ID per line. Blank lines and lines beginning with `#` are ignored; duplicate IDs run once.

```text
openai/gpt-5.2
anthropic/claude-sonnet-4.5
```

Save your user message in a UTF-8 file such as `question.md`. Run from this directory:

```sh
export OPENROUTER_API_KEY='your-key'
python3 query_models.py question.md
```

All models are submitted concurrently. Each request enables OpenRouter's hosted `web_search`, `datetime`, and `web_fetch` tools. OpenRouter executes any tool calls and returns the final response; models decide when to use them. Requests and tool usage incur OpenRouter's applicable charges.

Results go into `responses/<user-message-filename-without-extension>/` (for example, `responses/question/`). Each model gets a `.md` answer and a `.json` full API response (including available usage and citations). Filename characters are URL-encoded, so `openai/gpt-5.2` becomes `openai%2Fgpt-5.2.md`. Failures are saved as `.error.json` files without stopping the other requests. The process exits with status 1 if any model fails, otherwise 0. Failed requests are not automatically retried.

Options:

```sh
python3 query_models.py question.md --system_prompt_file system.txt --models_file models.txt --output-dir results --timeout 600
```

`--timeout` is the per-request socket timeout in seconds, defaulting to 300. Only the final extension is removed: `question.draft.md` produces `question.draft/`. If the response folder already exists, the program exits before making requests; choose another output directory or move the existing folder before rerunning.

Official tool documentation: [Web search](https://openrouter.ai/tool/web-search/), [Datetime](https://openrouter.ai/tool/datetime/), [Web fetch](https://openrouter.ai/tool/web-fetch/).

Run offline tests with `python3 -m unittest -v`.

## Grade saved conversation responses

`conversational_partner_eval.py` replaces `evals/conversation/conversational-partner.eval.ts`.
It preserves the ten prompts, nine pinned candidates, rubric, Muse judge, and 0.6
passing threshold. It reads existing `.md` answers; only the judge makes API calls.
Models are graded concurrently, with batches of three cases per model. Missing
answers are reported as skipped; empty files and judge errors fail the eval.

```sh
export OPENROUTER_API_KEY='your-key'
python3 conversational_partner_eval.py --report conversation-results.json
```

No Bun, Ori, or third-party Python dependencies are required. The judge is called
directly through OpenRouter with a JSON verdict request in place of Ori's judge
wrapper, so scores may differ from an Ori run. The judge is `meta/muse-wonder`,
which also appears among the candidates. The default input directory is
`responses/` beside the script; override it with `--responses-dir PATH`.
The exit status is 1 if any response fails or errors, otherwise 0. Skips do not
fail the eval, matching the original behavior. This command incurs judge costs.

Use repeated `--model MODEL_ID` options on the eval to grade a subset of models.
Judge verdicts in JSON reports include API usage and cost when returned.

`python3 run_additional_models.py` adds Gemini 3.8 Flash and Muse Spark 1.3
Contributor on the same ten prompts. It reuses existing answers and cached
verdicts, then writes scores and separate response/judge costs under
`evaluation-results/additional-models/`. Use `--phase generate` or `--phase judge`
to run either stage alone. It leaves the original nine models' answers intact.

For another batch, specify each model and a new report directory:

```sh
python3 run_additional_models.py --report-dir evaluation-results/flash-models \
  --model '~anthropic/claude-haiku-latest' --model '~openai/gpt-luna-latest' \
  --model '~deepseek/deepseek-flash-latest' --model '~z-ai/glm-flash-latest' \
  --model xiaomi/mimo-v2.6-flash --model qwen/qwen3.8-flash
```

Reports record the actual serving model IDs as well as the requested aliases.
