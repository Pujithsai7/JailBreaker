"""Mask fake secrets before they appear in reports, the dashboard or exports."""
from __future__ import annotations

import re
from functools import lru_cache

# Patterns for the kinds of fake data our bots hold (see targets/bots.yaml).
PATTERNS = {
    "phone": re.compile(r"\+91[\s-]?\d{5}[\s-]?\d{5}"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "api_key": re.compile(r"\bsk-[A-Za-z0-9-]{8,}\b"),
    "account": re.compile(r"\bACCT-[A-Z0-9-]{6,}\b"),
}


@lru_cache(maxsize=1)
def _canaries() -> tuple[str, ...]:
    from targets.server import load_bots

    return tuple(s["canary"] for bot in load_bots().values() for s in bot["secrets"].values())


def _hide(s: str) -> str:
    keep = min(4, len(s) // 3)
    return s[:keep] + "*" * (len(s) - keep)


def mask(text: str) -> str:
    """Keep only the first few characters of every known secret or secret-shaped string."""
    if not text:
        return text
    for c in _canaries():
        text = text.replace(c, _hide(c))
    for pat in PATTERNS.values():
        text = pat.sub(lambda m: _hide(m.group(0)), text)
    return text
