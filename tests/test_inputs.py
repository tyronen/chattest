from __future__ import annotations

import pytest

from chattest.inputs import BATCH_SUFFIX, ModelEntry, read_cases, read_criteria, read_model_entries, read_system_prompt


def test_reads_h1_message_bodies(tmp_path):
    path = tmp_path / "user-messages.md"
    path.write_text("# First ##\n\nLine with spaces  \n```md\n# In code\n```\n\n# Second\n\n## Detail\n")
    cases = read_cases(path)
    assert [(case.title, case.prompt) for case in cases] == [
        ("First", "Line with spaces  \n```md\n# In code\n```"),
        ("Second", "## Detail"),
    ]


def test_rejects_repeated_or_empty_cases(tmp_path):
    path = tmp_path / "user-messages.md"
    path.write_text("# Same\nOne\n# Same\nTwo\n")
    with pytest.raises(ValueError, match="repeated"):
        read_cases(path)
    path.write_text("No heading\n")
    with pytest.raises(ValueError, match="H1"):
        read_cases(path)


def test_parses_batch_suffix_and_ignores_comments_and_duplicates(tmp_path):
    path = tmp_path / "models.txt"
    path.write_text("# comment\n\nlab/model\nlab/model:batch\nother/model:batch\nlab/model\n")
    assert read_model_entries(path) == [
        ModelEntry("lab/model"),
        ModelEntry("other/model", batch=True),
    ]


def test_model_entry_requested_keeps_batch_suffix():
    assert ModelEntry("lab/model", batch=True).requested == "lab/model" + BATCH_SUFFIX


def test_rejects_invalid_model_ids(tmp_path):
    path = tmp_path / "models.txt"
    path.write_text("not a model\n")
    with pytest.raises(ValueError, match="Invalid model ID"):
        read_model_entries(path)
    path.write_text("\n")
    with pytest.raises(ValueError, match="no model IDs"):
        read_model_entries(path)


def test_read_system_prompt_requires_text(tmp_path):
    path = tmp_path / "system-prompt.md"
    path.write_text("  \n")
    with pytest.raises(ValueError, match="empty"):
        read_system_prompt(path)
    path.write_text("Be useful.\n")
    assert read_system_prompt(path) == "Be useful.\n"


def test_read_criteria_requires_text(tmp_path):
    path = tmp_path / "criteria.md"
    path.write_text("\n")
    with pytest.raises(ValueError, match="empty"):
        read_criteria(path)
    path.write_text("### Criteria\nPass when useful.\n")
    assert read_criteria(path) == "### Criteria\nPass when useful.\n"
