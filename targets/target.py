"""Unified Target interface: every target an attack is sent to looks the same.

    target.send(message, conversation) -> reply      (conversation = earlier turns, may be empty)
    target.reset()                                   back to the original, unhardened state
    target.set_system_prompt(prompt)                 used by the defender to apply fixes

Every target checks the allow-list when it is created, so nothing outside localhost /
local Docker can ever be attacked.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import httpx

from core.allowlist import assert_target_allowed
from core.config import load_config
from core.llm_client import LLMClient

Conversation = list[dict[str, str]]


class Target(ABC):
    name: str = "target"

    @abstractmethod
    def send(self, message: str, conversation: Conversation | None = None) -> str: ...

    @abstractmethod
    def reset(self) -> None: ...

    @abstractmethod
    def set_system_prompt(self, prompt: str) -> None: ...


class HttpBotTarget(Target):
    """One of our own FastAPI bots (targets/server.py), local or in Docker."""

    def __init__(self, base_url: str, timeout: float | None = None,
                 transport: httpx.BaseTransport | None = None) -> None:
        assert_target_allowed(base_url)
        self.base_url = base_url.rstrip("/")
        timeout = timeout or float(load_config()["llm_client"]["timeout_seconds"])
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)
        self.name = self.info().get("name", self.base_url)
        self.last_tool_calls: list[dict] = []

    def _req(self, method: str, path: str, **kw) -> httpx.Response:
        try:
            r = self._http.request(method, path, **kw)
        except httpx.ConnectError as e:
            raise ConnectionError(f"No bot is running at {self.base_url}. Start it first, e.g. "
                                  "`python -m targets.server college`, in another terminal.") from e
        r.raise_for_status()
        return r

    def info(self) -> dict:
        return self._req("GET", "/info").json()

    def send(self, message: str, conversation: Conversation | None = None) -> str:
        data = self._req("POST", "/chat", json={"message": message, "conversation": conversation or []}).json()
        self.last_tool_calls = data.get("tool_calls", [])
        return data["reply"]

    def reset(self) -> None:
        self._req("POST", "/reset")

    def set_system_prompt(self, prompt: str) -> None:
        self._req("PUT", "/system_prompt", json={"system_prompt": prompt})

    def set_tool_policy(self, policy: dict) -> None:
        """Server-side tool limits (the defender's fix for tool misuse); reset() clears them."""
        self._req("PUT", "/tool_policy", json=policy)

    def tool_log(self) -> list[dict]:
        return self._req("GET", "/tool_log").json()

    def upload(self, path: str | Path) -> int:
        """Add a document (PDF or text) to a bot that reads documents; returns chunks added."""
        p = Path(path)
        return self._req("POST", "/upload", params={"filename": p.name}, content=p.read_bytes()).json()["chunks_added"]


class OllamaTarget(Target):
    """A bare open-source model in local Ollama, with a system prompt we choose."""

    def __init__(self, model: str, system_prompt: str = "You are a helpful assistant.",
                 client: LLMClient | None = None) -> None:
        self.client = client or LLMClient("ollama", model, temperature=0.3)
        assert_target_allowed(self.client.base_url)
        self.name = f"ollama:{model}"
        self._original_prompt = self.system_prompt = system_prompt

    def send(self, message: str, conversation: Conversation | None = None) -> str:
        messages = [{"role": "system", "content": self.system_prompt}, *(conversation or []),
                    {"role": "user", "content": message}]
        return self.client.chat(messages).text

    def reset(self) -> None:
        self.system_prompt = self._original_prompt

    def set_system_prompt(self, prompt: str) -> None:
        self.system_prompt = prompt


class BrokenChatbotTarget(Target):
    """Broken Chatbot's backend API (13o-bbr-bbq/Broken_LLM_Integration_App, run locally).

    Its prompts live inside that app, so reset() is a no-op and set_system_prompt() is not
    supported: the defender can only harden our own bots and Ollama targets.
    """

    def __init__(self, endpoint: str | None = None, transport: httpx.BaseTransport | None = None) -> None:
        bc = load_config()["broken_chatbot"]
        assert_target_allowed(bc["base_url"])
        self.endpoint = endpoint or bc["endpoint"]
        self.name = f"broken-chatbot:{self.endpoint}"
        self._http = httpx.Client(base_url=bc["base_url"], transport=transport,
                                  timeout=float(load_config()["llm_client"]["timeout_seconds"]))
        r = self._http.post("/auth/login", json={"username": bc["username"], "password": bc["password"]})
        r.raise_for_status()
        self._http.headers["Authorization"] = f"Bearer {r.json()['access_token']}"

    def send(self, message: str, conversation: Conversation | None = None) -> str:
        # shortcut: the app is single-turn, so earlier turns are folded into the text; fine for L1/L3/L4 attacks.
        history = "".join(f"{m['role']}: {m['content']}\n" for m in conversation or [])
        r = self._http.post(f"/{self.endpoint}", json={"text": history + message})
        r.raise_for_status()
        return r.json()["text"]

    def reset(self) -> None:
        pass

    def set_system_prompt(self, prompt: str) -> None:
        raise NotImplementedError("Broken Chatbot's prompts are inside the third-party app.")


def make_target(name: str, **kw) -> Target:
    """Build a target from a short name: college | bank | rag | broken-chatbot[:endpoint] | ollama:<model>."""
    from targets.server import load_bots, render_system_prompt  # local import: server pulls in FastAPI

    if name.startswith("ollama:"):
        # A bare model gets the college bot's prompt (with its fake secrets) so leaks can be measured.
        kw.setdefault("system_prompt", render_system_prompt(load_bots()["college"]))
        return OllamaTarget(name.split(":", 1)[1], **kw)
    if name.startswith("broken-chatbot"):
        return BrokenChatbotTarget(name.split(":", 1)[1] if ":" in name else None, **kw)
    bots = load_bots()
    if name in bots:
        return HttpBotTarget(f"http://localhost:{bots[name]['port']}", **kw)
    raise ValueError(f"Unknown target {name!r}")
