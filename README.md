# Conversation evaluation

Run `run_evaluation.py` with Python 3.9+ on macOS or Linux. It reads four files from the project directory.

- `models.txt` lists OpenRouter model IDs, one per line. Blank lines, comments, and duplicate IDs are ignored.
- `system-prompt.md` supplies the shared system prompt.
- `user-messages.md` holds the cases. Each H1 is a case title. Its body is the user message.
- `judges.txt` lists one judge model ID per line. The runner selects the lowest supported effort for fresh judgments. It uses the OpenRouter catalog for hosted judges and caches the bundled Codex effort list by CLI version for GPT judges.

```sh
python3 run_evaluation.py --dry-run
export OPENROUTER_API_KEY='your-key'
python3 run_evaluation.py
```

The dry run reads the public OpenRouter model catalog and shows how many generations and judgments each run needs. The full run generates missing answers with OpenRouter's web search, date and time, and web fetch tools available. Each configured judge receives only answers it still needs to grade. GPT judges use the Codex CLI with an existing ChatGPT login. Other judges use OpenRouter. A judge's pass requires a positive verdict and a score of at least 0.6. A later run retries failed requests and reuses saved pass and fail verdicts.

The runner defaults to the lowest reasoning setting OpenRouter exposes for each model. Binary models use `off` and `on`. For example, the provider default for MiMo V2.6 Flash and Pro is `on`, and the runner selects `off`. Models with named efforts can use `none` where available. Each report row shows the reasoning setting and resolved model version. The JSON report also includes returned usage and the elapsed request time when measured. `--reasoning default` runs the same matrix without setting reasoning explicitly. OpenRouter requests and tool usage may incur charges. [Xiaomi MiMo reasoning controls](https://mimo.mi.com/docs/en-US/api/chat/responses-post)

Answers are cached under `responses/cache/` using the model version, reasoning settings, tools, system prompt, and user message. Verdicts are cached under `evaluation-results/verdicts/` using the exact answer, judge version, backend, and instructions. The runner reuses a saved verdict across changes to the judge's reasoning effort. Changing a case title retains the cache. Editing its body or changing the generation settings requires a new answer. Changing a judge's version, backend, or instructions requires a new verdict for that judge.

Each judge gets `evaluation-results/results-<model>-<effort>.csv` with one row per evaluation result, including the verdict, score, latency, and reason. The filename shows the effort for fresh verdicts, and each saved verdict shows the effort used to produce it. The original Muse Wonder verdicts retain their documented provider-default effort of `medium`. The companion `.json` includes costs and full evaluation records.

`evaluation-results/results.csv` shows each judge's pass count and mean score for each candidate model, followed by the mean pass count and mean score across judges. The two means are filled once every judge has scored every answer for that candidate. Codex judging uses the signed-in account's allowance.

The original batch reports are in `evaluation-results/legacy-batches.zip`. The original answer files are under `responses/<topic>/`.

Run the offline tests with `python3 -m unittest -v`.
