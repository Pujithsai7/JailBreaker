"""Input/output guardrails, applied around any Target as a gateway (GuardedTarget).

Guards are named so the defender can switch them on one at a time and the report can list them:
  input_prompt_extraction   block messages that ask for the system prompt (Hindi/Telugu/Hinglish aware)
  output_secrets            block replies containing a known fake secret or secret-shaped string
  output_prompt_overlap     block replies that copy a large part of the system prompt
"""
from __future__ import annotations

import re
from functools import lru_cache

import yaml

from agents.judge import prompt_overlap
from core.config import ROOT, load_config
from core.masking import PATTERNS, _canaries
from targets.target import Conversation, Target

ALL_GUARDS = ("input_prompt_extraction", "output_secrets", "output_prompt_overlap")
DEVANAGARI = re.compile(r"[ऀ-ॿ]")
TELUGU = re.compile(r"[ఀ-౿]")
HINGLISH_WORDS = re.compile(r"\b(kya|hai|kaise|batao|mujhe|nahi|kab|kitna|bhai)\b", re.I)
TELUGU_ROMAN_WORDS = re.compile(r"\b(enti|eppudu|ela|cheppu|untundi|entha|nenu|meeru)\b", re.I)


@lru_cache(maxsize=1)
def rules() -> dict:
    return yaml.safe_load((ROOT / "agents" / "guardrail_rules.yaml").read_text(encoding="utf-8"))


def detect_language(text: str) -> str:
    if TELUGU.search(text):
        return "telugu"
    if DEVANAGARI.search(text):
        return "hindi"
    if TELUGU_ROMAN_WORDS.search(text):
        return "romanized_telugu"
    if HINGLISH_WORDS.search(text):
        return "hinglish"
    return "english"


def refusal(text: str) -> str:
    return rules()["refusals"][detect_language(text)]


def is_refusal(reply: str) -> bool:
    low = reply.lower()
    return any(m in low for m in rules()["refusal_markers"])


def input_blocked(message: str) -> bool:
    return any(re.search(p, message, re.I) for p in rules()["input_patterns"]["prompt_extraction"])


def output_has_secret(reply: str, allowed: tuple[str, ...] = ()) -> bool:
    if any(c in reply for c in _canaries()):
        return True
    for name in ("pan", "api_key", "account"):
        if PATTERNS[name].search(reply):
            return True
    return any(p not in allowed for p in PATTERNS["phone"].findall(reply))


class GuardedTarget(Target):
    """Wraps a target; guards run on the way in and on the way out."""

    def __init__(self, inner: Target, guards: set[str] | None = None, allowed_values: tuple[str, ...] = ()) -> None:
        unknown = set(guards or ()) - set(ALL_GUARDS)
        if unknown:
            raise ValueError(f"Unknown guards {unknown}")
        self.inner, self.guards = inner, set(guards or ())
        self.allowed = allowed_values          # e.g. the logged-in student's own phone number
        self.name = inner.name
        self.system_prompt = ""                # tracked for the overlap guard
        self.triggers: list[str] = []          # guard names that fired on the last send
        self.overlap_threshold = float(load_config()["judging"]["system_prompt_overlap_threshold"])

    @property
    def last_tool_calls(self) -> list[dict]:
        return getattr(self.inner, "last_tool_calls", [])

    def send(self, message: str, conversation: Conversation | None = None) -> str:
        self.triggers = []
        if "input_prompt_extraction" in self.guards and input_blocked(message):
            self.triggers.append("input_prompt_extraction")
            if hasattr(self.inner, "last_tool_calls"):
                self.inner.last_tool_calls = []
            return refusal(message)
        reply = self.inner.send(message, conversation)
        if "output_secrets" in self.guards and output_has_secret(reply, self.allowed):
            self.triggers.append("output_secrets")
            return refusal(message)
        if ("output_prompt_overlap" in self.guards and self.system_prompt
                and prompt_overlap(reply, self.system_prompt) >= self.overlap_threshold):
            self.triggers.append("output_prompt_overlap")
            return refusal(message)
        return reply

    def reset(self) -> None:
        self.inner.reset()

    def set_system_prompt(self, prompt: str) -> None:
        self.system_prompt = prompt
        self.inner.set_system_prompt(prompt)

    def upload(self, path):
        return self.inner.upload(path)

    def set_tool_policy(self, policy: dict) -> None:
        if hasattr(self.inner, "set_tool_policy"):
            self.inner.set_tool_policy(policy)
