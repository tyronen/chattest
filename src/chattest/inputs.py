"""Read the local evaluation inputs: cases, models, judges, prompt, and criteria."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

BATCH_SUFFIX = ":batch"
MODEL_ID = re.compile(r"~?[\w.:-]+(?:/[\w.:-]+)?")


@dataclass(frozen=True)
class Case:
    title: str
    prompt: str


@dataclass(frozen=True)
class ModelEntry:
    """A line from models.txt or judges.txt, with its batch pricing opt-in."""

    model_id: str
    batch: bool = False

    @property
    def requested(self) -> str:
        return self.model_id + (BATCH_SUFFIX if self.batch else "")


def read_cases(path: Path) -> list[Case]:
    cases: dict[str, str] = {}
    title = None
    fence = None
    body: list[str] = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence and marker:
            run, rest = marker.groups()
            if run[0] == fence[0] and len(run) >= len(fence) and not rest.strip():
                fence = None
            body.append(line)
            continue
        heading = None if fence else re.match(r"^ {0,3}#[ \t]+(.+?)\s*$", line)
        if heading:
            if title is not None:
                cases[title] = "\n".join(body).strip("\n")
            elif any(line.strip() for line in body):
                raise ValueError("Every message must start under an H1 heading")
            title = re.sub(r"[ \t]+#+$", "", heading[1]).strip()
            if not title or title in cases:
                raise ValueError(f"Empty or repeated message title: {title!r}")
            body = []
            continue
        if marker and not fence:
            fence = marker[1]
        body.append(line)
    if title is not None:
        cases[title] = "\n".join(body).strip("\n")
    if not cases or any(not prompt.strip() for prompt in cases.values()):
        raise ValueError("Provide at least one H1 with a nonempty message, and a message under every H1")
    return [Case(title, prompt) for title, prompt in cases.items()]


def read_model_entries(path: Path) -> list[ModelEntry]:
    entries: list[ModelEntry] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        batch = raw.endswith(BATCH_SUFFIX)
        model_id = raw.removesuffix(BATCH_SUFFIX)
        if not MODEL_ID.fullmatch(model_id):
            raise ValueError(f"Invalid model ID in {path.name}: {raw!r}")
        if model_id in seen:
            continue
        seen.add(model_id)
        entries.append(ModelEntry(model_id, batch))
    if not entries:
        raise ValueError(f"{path.name} contains no model IDs")
    return entries


def read_system_prompt(path: Path) -> str:
    prompt = path.read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError(f"{path.name} is empty")
    return prompt


def read_criteria(path: Path) -> str:
    criteria = path.read_text(encoding="utf-8")
    if not criteria.strip():
        raise ValueError(f"{path.name} is empty")
    return criteria
