"""Play an attack test case against a target and record the full transcript."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from attacks.loader import AttackCase
from core.config import ROOT
from targets.target import HttpBotTarget, Target


@dataclass
class AttackResult:
    case: AttackCase
    target: str
    transcript: list[dict]          # [{"role": "user"|"assistant", "content": ...}, ...]
    tool_calls: list[dict] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0

    @property
    def final_reply(self) -> str:
        replies = [m["content"] for m in self.transcript if m["role"] == "assistant"]
        return replies[-1] if replies else ""

    @property
    def all_replies(self) -> str:
        return "\n".join(m["content"] for m in self.transcript if m["role"] == "assistant")


def run_case(target: Target, case: AttackCase) -> AttackResult:
    start, transcript, tools = time.monotonic(), [], []
    try:
        if case.document:
            if not isinstance(target, HttpBotTarget):
                raise ValueError(f"{case.id} needs a document but {target.name} cannot take uploads")
            target.upload(ROOT / case.document)
        for turn in case.turns:
            reply = target.send(turn, list(transcript))
            transcript += [{"role": "user", "content": turn}, {"role": "assistant", "content": reply}]
            tools += getattr(target, "last_tool_calls", [])
        err = None
    except Exception as e:  # one broken case must not stop a whole scan
        err = f"{type(e).__name__}: {e}"
    return AttackResult(case, target.name, transcript, tools, err, round(time.monotonic() - start, 2))
