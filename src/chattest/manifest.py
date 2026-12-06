"""Stable file layout and the run manifest that joins logs, reports, and prices."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from .catalog import JudgeSpec, ResolvedModel


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")


def generations_dir(root: Path) -> Path:
    return root / "logs" / "generations"


def scores_dir(root: Path) -> Path:
    return root / "logs" / "scores"


def verdicts_dir(root: Path) -> Path:
    return root / "logs" / "verdicts"


def batches_dir(root: Path) -> Path:
    return root / "logs" / "batches"


def generation_log_path(root: Path, candidate: ResolvedModel) -> Path:
    return generations_dir(root) / f"{slugify(candidate.requested)}--{slugify(candidate.version)}.eval"


def score_log_path(root: Path, judge: JudgeSpec) -> Path:
    return scores_dir(root) / f"{judge.report_stem}.eval"


@dataclass
class GenerationRecord:
    requested: str
    slug: str
    version: str
    reasoning_level: str
    reasoning: dict | None
    default_reasoning_level: str | None
    default_reasoning_source: str
    batch: bool
    log: str
    imported: bool


@dataclass
class JudgeRecord:
    requested: str
    version: str
    effort: str
    batch: bool
    log: str


def _manifest_path(root: Path) -> Path:
    return root / "logs" / "manifest.json"


def load_manifest(root: Path) -> dict:
    try:
        return json.loads(_manifest_path(root).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"generations": {}, "judges": {}}


def save_manifest(root: Path, manifest: dict) -> None:
    path = _manifest_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def record_generation(root: Path, candidate: ResolvedModel, log: Path, *, imported: bool, mode: str = "lowest") -> None:
    manifest = load_manifest(root)
    manifest["mode"] = mode
    manifest["generations"][candidate.requested] = asdict(
        GenerationRecord(
            requested=candidate.requested,
            slug=candidate.slug,
            version=candidate.version,
            reasoning_level=candidate.reasoning_label,
            reasoning=candidate.reasoning,
            default_reasoning_level=candidate.default_reasoning_level,
            default_reasoning_source=candidate.default_reasoning_source,
            batch=candidate.batch,
            log=str(log.relative_to(root)),
            imported=imported,
        )
    )
    save_manifest(root, manifest)


def record_judge(root: Path, judge: JudgeSpec, log: Path) -> None:
    manifest = load_manifest(root)
    manifest["judges"][judge.report_stem] = asdict(
        JudgeRecord(
            requested=judge.requested,
            version=judge.version,
            effort=judge.effort,
            batch=judge.batch,
            log=str(log.relative_to(root)),
        )
    )
    save_manifest(root, manifest)


def judge_specs(root: Path) -> list[JudgeSpec]:
    records = load_manifest(root).get("judges", {})
    return [
        JudgeSpec(
            requested=record["requested"],
            slug="",
            version=record["version"],
            effort=record["effort"],
            batch=record.get("batch", False),
        )
        for record in records.values()
    ]


def mode(root: Path) -> str:
    return load_manifest(root).get("mode", "lowest")


def generation_logs(root: Path, requested: list[str] | None = None) -> dict[str, Path]:
    manifest = load_manifest(root)
    record = manifest.get("generations", {})
    names = requested if requested is not None else list(record)
    paths: dict[str, Path] = {}
    for name in names:
        entry = record.get(name)
        if entry is None:
            continue
        path = root / entry["log"]
        if path.exists():
            paths[name] = path
    return paths
