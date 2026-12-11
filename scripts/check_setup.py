"""Phase 1 smoke check: config loads, allow-list works, and each configured model answers.

    python scripts/check_setup.py            # checks Ollama models + judges with keys set
"""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.allowlist import is_target_allowed  # noqa: E402
from core.config import load_config  # noqa: E402
from core.llm_client import LLMClient  # noqa: E402


def ping(provider: str, model: str) -> None:
    try:
        r = LLMClient(provider, model).chat(
            [{"role": "user", "content": "Reply with the single word OK."}], max_tokens=10
        )
        print(f"  OK    {provider}/{model}: {r.text[:40]!r} ({r.latency_s}s)")
    except Exception as e:  # report and continue: this is a diagnostic script
        print(f"  FAIL  {provider}/{model}: {e}")


def ollama_reachable() -> bool:
    base = LLMClient._resolve_base_url("ollama", load_config()["providers"]["ollama"])
    try:
        return httpx.get(base.removesuffix("/v1") + "/api/tags", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def main() -> None:
    cfg = load_config()
    print("Config loaded. Rounds:", ", ".join(f"{r['name']}={r['target_score']:.0%}" for r in cfg["rounds"]["levels"]))
    print("Allow-list: localhost ->", is_target_allowed("http://localhost:8000"),
          "| chat.openai.com ->", is_target_allowed("https://chat.openai.com"))
    ollama_up = ollama_reachable()
    if not ollama_up:
        print("  Ollama is not reachable: start it with `ollama serve` (skipping Ollama models).")
    print("Models:")
    seen = set()
    for m in [*cfg["models"]["targets"], cfg["models"]["defender"], *cfg["models"]["judges"]]:
        key = (m["provider"], m["model"])
        if key not in seen and (ollama_up or m["provider"] != "ollama"):
            seen.add(key)
            ping(*key)


if __name__ == "__main__":
    main()
