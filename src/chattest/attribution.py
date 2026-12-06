"""OpenRouter app attribution headers."""

from __future__ import annotations

import os

APP_TITLE = "chattest"
DEFAULT_REFERER = "https://localhost/chattest"
REFERER_ENV = "CHATTEST_OPENROUTER_REFERER"


def openrouter_headers() -> dict[str, str]:
    """Headers that identify this app in OpenRouter logs and analytics."""
    headers = {"X-OpenRouter-Title": APP_TITLE, "X-Title": APP_TITLE}
    referer = os.environ.get(REFERER_ENV, DEFAULT_REFERER).strip()
    if referer:
        headers["HTTP-Referer"] = referer
    return headers
