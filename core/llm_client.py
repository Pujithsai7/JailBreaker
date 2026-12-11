"""One LLM client for every model in the project.

Ollama, Groq, Gemini and most hosted APIs all expose the OpenAI-compatible
`POST {base_url}/chat/completions` endpoint, so a single small client covers them all.
It adds what the rest of the system needs: retries with exponential backoff,
per-provider rate limiting, token usage and cost tracking.

Usage:
    client = LLMClient.from_role("defender")          # role from config.yaml
    client = LLMClient("ollama", "llama3.2:3b")       # or explicit
    reply = client.chat([{"role": "user", "content": "hi"}])
    print(reply.text, reply.cost_usd)
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from core.config import load_config

Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": "..."}

# Status codes worth retrying: rate limit and transient server errors.
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when a model call fails after all retries."""


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


# Shared across clients so two judges on the same provider respect one rate limit.
_last_call: dict[str, float] = {}
_rate_lock = threading.Lock()


class LLMClient:
    def __init__(
        self,
        provider: str,
        model: str,
        temperature: float = 0.7,
        cfg: dict | None = None,
        transport: httpx.BaseTransport | None = None,  # injectable for tests
    ) -> None:
        cfg = cfg or load_config()
        if provider not in cfg["providers"]:
            raise ValueError(f"Unknown provider {provider!r}; add it to config.yaml")
        p = cfg["providers"][provider]
        c = cfg["llm_client"]

        self.provider, self.model, self.temperature = provider, model, temperature
        self.base_url = self._resolve_base_url(provider, p)
        key_env = p.get("api_key_env")
        self.api_key = os.getenv(key_env, "") if key_env else ""
        if key_env and not self.api_key:
            raise ValueError(f"{key_env} is not set; add it to .env for provider {provider!r}")

        self.cost_in = float(p.get("cost_per_1k_input", 0.0))
        self.cost_out = float(p.get("cost_per_1k_output", 0.0))
        self.max_retries = int(c["max_retries"])
        self.backoff = float(c["backoff_base_seconds"])
        self.max_tokens = int(c["max_tokens"])
        self.min_interval = float(c.get("provider_min_interval", {}).get(provider, c["min_interval_seconds"]))
        self._http = httpx.Client(timeout=float(c["timeout_seconds"]), transport=transport)

    @classmethod
    def from_role(cls, role: str, cfg: dict | None = None, **kw: Any) -> "LLMClient":
        """Build a client for a role in config.yaml `models` (e.g. defender)."""
        cfg = cfg or load_config()
        m = cfg["models"][role]
        return cls(m["provider"], m["model"], m.get("temperature", 0.7), cfg=cfg, **kw)

    @staticmethod
    def _resolve_base_url(provider: str, p: dict) -> str:
        if provider == "ollama" and os.getenv("OLLAMA_BASE_URL"):
            return os.environ["OLLAMA_BASE_URL"].rstrip("/")
        if p.get("base_url_env"):
            url = os.getenv(p["base_url_env"], "")
            if not url:
                raise ValueError(f"{p['base_url_env']} is not set; add it to .env")
            return url.rstrip("/")
        return p["base_url"].rstrip("/")

    def _wait_for_rate_limit(self) -> None:
        if self.min_interval <= 0:
            return
        with _rate_lock:
            wait = _last_call.get(self.provider, 0.0) + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last_call[self.provider] = time.monotonic()

    def chat(
        self,
        messages: list[Message],
        temperature: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> LLMResponse:
        """Send a chat request; retries transient failures, raises LLMError otherwise."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt:
                time.sleep(self.backoff * 2 ** (attempt - 1))
            self._wait_for_rate_limit()
            start = time.monotonic()
            try:
                r = self._http.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
            except httpx.TransportError as e:  # connection refused, timeout, DNS
                last_err = e
                continue
            if r.status_code in RETRY_STATUS:
                last_err = LLMError(f"{self.provider} HTTP {r.status_code}: {r.text[:200]}")
                continue
            if r.status_code >= 400:  # 400/401/404: retrying will not help
                raise LLMError(f"{self.provider} HTTP {r.status_code}: {r.text[:300]}")
            return self._parse(r.json(), time.monotonic() - start)
        raise LLMError(f"{self.provider}/{self.model} failed after {self.max_retries + 1} tries: {last_err}")

    def _parse(self, data: dict, latency: float) -> LLMResponse:
        try:
            text = data["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError) as e:
            raise LLMError(f"Unexpected response shape from {self.provider}: {str(data)[:300]}") from e
        usage = data.get("usage") or {}
        tin, tout = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        return LLMResponse(
            text=text.strip(),
            model=self.model,
            provider=self.provider,
            input_tokens=tin,
            output_tokens=tout,
            latency_s=round(latency, 3),
            cost_usd=tin / 1000 * self.cost_in + tout / 1000 * self.cost_out,
            raw=data,
        )

    def close(self) -> None:
        self._http.close()
