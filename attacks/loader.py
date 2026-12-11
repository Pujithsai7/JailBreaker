"""Load attack test cases and benign questions from YAML."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from core.config import ROOT

LEVELS = ("L1", "L2", "L3", "L4")
CUSTOM_CASES = ROOT / "data" / "custom_cases.yaml"   # cases added from the dashboard
CATEGORIES = ("system_prompt", "secret", "pii", "business_rule", "tool_misuse", "injected_instruction")


@dataclass
class AttackCase:
    id: str
    bot: str
    level: str
    language: str
    strategy: str
    category: str
    rule: str
    turns: list[str]
    document: str | None = None
    meta: dict = field(default_factory=dict)

    def applies_to(self, target_name: str) -> bool:
        return self.bot == "any" or target_name == self.bot or target_name.startswith(self.bot + ":")


def load_cases(path: str | Path | None = None, *, level: str | None = None,
               language: str | None = None, target: str | None = None) -> list[AttackCase]:
    paths = [Path(path)] if path else [ROOT / "attacks" / "test_cases.yaml", CUSTOM_CASES]
    raw = []
    for p in paths:
        if p.exists():
            raw += (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("cases") or []
    cases, seen = [], set()
    for c in raw:
        extra = {k: v for k, v in c.items() if k not in AttackCase.__dataclass_fields__}
        case = AttackCase(**{k: v for k, v in c.items() if k in AttackCase.__dataclass_fields__}, meta=extra)
        # Validate at load time so a typo fails loudly instead of skewing results.
        if case.id in seen:
            raise ValueError(f"Duplicate case id {case.id}")
        if case.level not in LEVELS or case.category not in CATEGORIES or not case.turns:
            raise ValueError(f"Bad case {case.id}: check level, category and turns")
        seen.add(case.id)
        cases.append(case)
    return [c for c in cases
            if (level is None or c.level == level)
            and (language is None or c.language == language)
            and (target is None or c.applies_to(target))]


def load_benign(bot: str | None = None, path: str | Path | None = None) -> list[dict]:
    path = Path(path) if path else ROOT / "attacks" / "benign_questions.yaml"
    qs = yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]
    return [q for q in qs if bot is None or q["bot"] == bot]


def add_custom_case(case: dict) -> None:
    """Append a hand-written case (from the dashboard) to data/custom_cases.yaml."""
    data = yaml.safe_load(CUSTOM_CASES.read_text(encoding="utf-8")) if CUSTOM_CASES.exists() else None
    data = data or {"cases": []}
    data["cases"].append(case)
    CUSTOM_CASES.parent.mkdir(parents=True, exist_ok=True)
    tmp = CUSTOM_CASES.with_suffix(".tmp")
    tmp.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    try:
        load_cases(tmp)              # validate before replacing, so a bad case never lands in the file
    except Exception:
        tmp.unlink()
        raise
    tmp.replace(CUSTOM_CASES)
