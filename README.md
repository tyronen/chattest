# Conversation evaluation

Run `run_evaluation.py` with Python 3.9+ on macOS or Linux. It reads three files from the project directory.

- `models.txt` lists OpenRouter model IDs, one per line. Blank lines, comments, and duplicate IDs are ignored.
- `system-prompt.md` supplies the shared system prompt.
- `user-messages.md` holds the cases. Each H1 is a case title. Its body is the user message.

```sh
python3 run_evaluation.py --dry-run
export OPENROUTER_API_KEY='your-key'
python3 run_evaluation.py
```

The dry run reads the public OpenRouter model catalog and counts cache misses. The full run generates missing answers with OpenRouter's web search, date and time, and web fetch tools available. Muse Wonder then grades answers that lack a matching verdict. A pass requires a positive verdict and a score of at least 0.6. Failed API calls are retried on the next run. A failed rubric verdict is cached and reused.

The runner defaults to the lowest reasoning setting OpenRouter exposes for each model. Binary models use `off` and `on`. For example, the provider default for MiMo V2.6 Flash and Pro is `on`, and the runner selects `off`. Models with named efforts can use `none` where available. Each report row shows the reasoning setting and resolved model version. The JSON report also includes returned usage and the elapsed request time when measured. `--reasoning default` runs the same matrix without setting reasoning explicitly. OpenRouter requests and tool usage may incur charges. [Xiaomi MiMo reasoning controls](https://mimo.mi.com/docs/en-US/api/chat/responses-post)

Answers are cached under `responses/cache/` using the model version, reasoning settings, tools, system prompt, and user message. Verdicts are cached under `evaluation-results/verdicts/` using the exact answer and the judge version and instructions. Changing a case title retains the cache. Editing its body or changing the generation settings requires a new answer. Changing the judge version or instructions keeps the answer and requires a new verdict.

The latest report goes to `evaluation-results/results.md` and `evaluation-results/results.json`. The original batch reports are in `evaluation-results/legacy-batches.zip`. For requests that omitted the reasoning setting, the runner assumes today's documented provider default also applied to earlier runs of the same model version. It reuses the saved answer and verdict when the setting matches. The JSON report records the source of the reasoning setting. The original response files are under `responses/<topic>/`.

Run the offline tests with `python3 -m unittest -v`.
