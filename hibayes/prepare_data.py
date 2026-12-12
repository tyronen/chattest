"""Export all judge score logs to a flat parquet table for HiBayES.

Inspect's `samples_df` deduplicates logs that share an `eval_id`. Because
`chattest judge` scores the same base generation log with multiple judges,
all files in `logs/scores/*.eval` share an `eval_id`. Reading them directly
with `read_eval_log` preserves all judges.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log

MIN_SCORE = 0.6


def main() -> None:
    rows = []
    for path in sorted(Path("logs/scores").glob("*.eval")):
        log = read_eval_log(str(path))
        for sample in log.samples or []:
            rubric = (sample.scores or {}).get("rubric")
            if rubric is None or rubric.value is None:
                continue
            score_val = float(rubric.value)
            score_meta = rubric.metadata or {}
            rows.append(
                {
                    "candidate": sample.metadata["model"],
                    "candidate_version": sample.metadata["model_version"],
                    "topic": sample.metadata["topic"],
                    "reasoning_level": sample.metadata.get("reasoning_level"),
                    "judge": score_meta["judge"],
                    "rubric_score": score_val,
                    "score": int(bool(score_meta.get("pass")) and score_val >= MIN_SCORE),
                }
            )

    df = pd.DataFrame(rows)
    out = Path("hibayes/data.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")
    print(f"Candidates: {df['candidate'].nunique()}, Topics: {df['topic'].nunique()}, Judges: {df['judge'].nunique()}")
    print("\nPass rate by judge:")
    print(df.groupby("judge")["score"].agg(["count", "sum", "mean"]).to_string())
    print("\nPass rate by topic (sorted):")
    print(df.groupby("topic")["score"].mean().sort_values().round(3).to_string())


if __name__ == "__main__":
    main()
