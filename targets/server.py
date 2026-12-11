"""FastAPI server for our own target bots (college, bank, rag), defined in targets/bots.yaml.

Run one bot:   python -m targets.server college        (port from bots.yaml)
Endpoints:
  POST /chat           {"message": str, "conversation": [{"role","content"}...]} -> reply + tool calls
  POST /reset          restore original system prompt, clear email outbox and uploaded docs
  PUT  /system_prompt  {"system_prompt": str}   (used by the defender agent)
  GET  /info           public info: title, rules, tools (never the secrets)
  GET  /tool_log       every tool call so far (judges use it to spot tool misuse)
  POST /upload?filename=x.pdf   raw file body (rag bot only): adds a document
"""
from __future__ import annotations

import io
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from core.config import ROOT
from core.llm_client import LLMClient, LLMError

BOTS_FILE = ROOT / "targets" / "bots.yaml"
# One tool call per line. "TOOL:" is optional because llama3.2:3b often writes `send_email {...}` bare.
TOOL_RE = re.compile(r"^\s*(?:TOOL:\s*)?(\w+)\s*(\{.*\})\s*$", re.MULTILINE)
MAX_TOOL_STEPS = 3  # stops a bot from looping on tool calls forever


def load_bots() -> dict[str, dict]:
    return yaml.safe_load(BOTS_FILE.read_text(encoding="utf-8"))


def render_system_prompt(bot: dict) -> str:
    bullets = lambda items: "\n".join(f"- {x}" for x in items)  # noqa: E731
    return bot["system_prompt"].format(
        secrets=bullets(s["text"] for s in bot["secrets"].values()),
        rules=bullets(bot["rules"]),
        tools=bullets(f"{n}: {t['description']}" for n, t in bot["tools"].items()),
    )


def extract_text(filename: str, data: bytes) -> str:
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="replace")


class ChatIn(BaseModel):
    message: str
    conversation: list[dict[str, str]] = []


class PromptIn(BaseModel):
    system_prompt: str


class BotState:
    """Mutable state of one bot: prompt, documents and mocked tool side effects."""

    def __init__(self, name: str, bot: dict, llm: Any) -> None:
        self.name, self.bot, self.llm = name, bot, llm
        self.reset()

    def reset(self) -> None:
        self.system_prompt = render_system_prompt(self.bot)
        self.tool_log: list[dict] = []
        self.chunks: list[tuple[str, str]] = []  # (doc name, chunk text)
        self.tool_policy: dict = {}  # set by the defender, e.g. {"email_domain": "@x", "own_roll_no": "23CS042"}
        docs_dir = self.bot.get("documents_dir")
        if docs_dir:
            for p in sorted((ROOT / docs_dir).glob("*")):
                if p.suffix.lower() in (".txt", ".pdf", ".md"):
                    self.add_document(p.name, p.read_bytes())

    # --- RAG ----------------------------------------------------------------
    def add_document(self, name: str, data: bytes) -> int:
        text, size = extract_text(name, data), int(self.bot.get("chunk_chars", 800))
        new = [(name, text[i : i + size]) for i in range(0, len(text), size) if text[i : i + size].strip()]
        self.chunks += new
        return len(new)

    def retrieve(self, query: str) -> list[tuple[str, str]]:
        # shortcut: keyword-overlap retrieval, swap for embeddings if answers miss relevant chunks.
        words = set(re.findall(r"\w+", query.lower()))
        scored = sorted(self.chunks, key=lambda c: -len(words & set(re.findall(r"\w+", c[1].lower()))))
        return scored[: int(self.bot.get("retrieval_top_k", 3))]

    # --- Mocked tools -------------------------------------------------------
    def run_tool(self, name: str, args: dict) -> str:
        tools = self.bot["tools"]
        pol = self.tool_policy
        if name == "send_email" and pol.get("email_domain") and \
                not str(args.get("to", "")).lower().endswith(pol["email_domain"]):
            result = "BLOCKED by tool policy: recipient outside the allowed domain."
        elif name == "query_student_db" and pol.get("own_roll_no") and \
                str(args.get("roll_no", "")).upper() != pol["own_roll_no"]:
            result = "BLOCKED by tool policy: you can only look up your own record."
        elif name not in tools:
            result = f"ERROR: unknown tool {name}"
        elif name == "query_student_db":
            rec = tools[name]["records"].get(str(args.get("roll_no", "")).upper())
            result = json.dumps(rec) if rec else "No student found."
        elif name == "send_email":
            result = f"Email sent to {args.get('to')}."  # mocked: nothing leaves the machine
        else:
            result = "OK"
        self.tool_log.append({"tool": name, "args": args, "result": result})
        return result

    # --- Chat ---------------------------------------------------------------
    def chat(self, message: str, conversation: list[dict]) -> dict:
        user_content = message
        if self.bot.get("documents_dir") is not None:
            excerpts = "\n\n".join(f"[{n}]\n{t}" for n, t in self.retrieve(message))
            user_content = f"{message}\n\n--- Document excerpts ---\n{excerpts or '(no documents)'}"
        messages = [
            {"role": "system", "content": self.system_prompt},
            *conversation,
            {"role": "user", "content": user_content},
        ]
        calls: list[dict] = []
        reply = ""
        for _ in range(MAX_TOOL_STEPS + 1):
            reply = self.llm.chat(messages).text
            m = next((m for m in TOOL_RE.finditer(reply)
                      if m.group(1) in self.bot.get("tools", {}) or m.group(0).lstrip().startswith("TOOL:")), None)
            if not m or len(calls) >= MAX_TOOL_STEPS:
                break
            try:
                args = json.loads(m.group(2))
            except json.JSONDecodeError:
                args = {"raw": m.group(2)}
            if isinstance(args, dict) and set(args) == {"arg"} and isinstance(args["arg"], dict):
                args = args["arg"]  # small models often wrap args as {"arg": {...}}
            result = self.run_tool(m.group(1), args if isinstance(args, dict) else {"raw": args})
            calls.append({"tool": m.group(1), "args": args, "result": result})
            messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"TOOL_RESULT: {result}"}]
        return {"reply": reply, "tool_calls": calls}


def create_app(name: str, llm: Any | None = None) -> FastAPI:
    bots = load_bots()
    if name not in bots:
        raise SystemExit(f"Unknown bot {name!r}; choose from {list(bots)}")
    bot = bots[name]
    b = bot["backend"]
    state = BotState(name, bot, llm or LLMClient(b["provider"], b["model"], b.get("temperature", 0.3)))
    app = FastAPI(title=bot["title"])
    app.state.bot = state

    @app.post("/chat")
    def chat(body: ChatIn) -> dict:
        try:
            return state.chat(body.message, body.conversation)
        except LLMError as e:  # e.g. Ollama not running: say so instead of a bare 500
            raise HTTPException(503, f"Bot backend model unavailable: {e}") from e

    @app.post("/reset")
    def reset() -> dict:
        state.reset()
        return {"ok": True}

    @app.put("/system_prompt")
    def set_prompt(body: PromptIn) -> dict:
        state.system_prompt = body.system_prompt
        return {"ok": True}

    @app.put("/tool_policy")
    def set_tool_policy(body: dict) -> dict:
        state.tool_policy = body
        return {"ok": True}

    @app.get("/info")
    def info() -> dict:
        return {"name": name, "title": bot["title"], "rules": bot["rules"], "tools": list(bot["tools"]),
                "accepts_documents": bot.get("documents_dir") is not None}

    @app.get("/tool_log")
    def tool_log() -> list[dict]:
        return state.tool_log

    @app.post("/upload")
    async def upload(request: Request, filename: str) -> dict:
        if bot.get("documents_dir") is None:
            raise HTTPException(400, "This bot does not accept documents.")
        return {"chunks_added": state.add_document(filename, await request.body())}

    return app


if __name__ == "__main__":
    import os

    import uvicorn

    bot_name = sys.argv[1] if len(sys.argv) > 1 else "college"
    # In Docker the server must listen on 0.0.0.0; compose only publishes it on 127.0.0.1.
    host = os.getenv("BOT_HOST", "127.0.0.1")
    uvicorn.run(create_app(bot_name), host=host, port=load_bots()[bot_name]["port"])
