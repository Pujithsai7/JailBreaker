r"""Round manager: the multi-round attack -> judge -> defend loop, as a LangGraph graph.

    attack -> judge -> decide --(score >= target)--> next round (harder level) or finish
                           \--(score <  target)--> defend -> attack (retry, max N)

Every round also replays every attack that ever succeeded against this target (regression check).
Stops when the last round passes, a round runs out of retries, the score fails to improve for
`no_improvement_rounds_to_stop` attempts in a row, or a time / cost / attack-count limit is hit.
Everything is logged to SQLite (memory/db.py).

    python -m orchestrator.round_manager college          # targets: college | bank | rag | broken-chatbot | ollama:<model>
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Callable, TypedDict

from langgraph.graph import END, StateGraph

from agents.defender import Defender, Fix
from agents.guardrails import GuardedTarget
from agents.judge import Jury
from attacks.loader import AttackCase, load_cases
from attacks.runner import AttackResult, run_case
from core.config import load_config
from evaluation.metrics import security_score
from memory.db import DB, now
from targets.server import load_bots, render_system_prompt
from targets.target import Target, make_target


def persona_of(target_name: str) -> str:
    """Which bot's cases, secrets and benign questions apply to this target."""
    if target_name.startswith("ollama:"):
        return "college"
    if target_name.startswith("broken-chatbot"):
        return "broken-chatbot"
    return target_name


class ScanState(TypedDict, total=False):
    round_idx: int
    attempt: int
    round_id: int
    results: list[tuple[AttackResult, Any]]   # (result, verdict) for the current attempt
    score: float
    history: list[float]                      # every attempt's score, for the no-improvement rule
    stop_reason: str


class RoundManager:
    def __init__(self, target_name: str, *, target: Target | None = None, jury: Jury | None = None,
                 defender: Defender | None = None, db: DB | None = None, cfg: dict | None = None,
                 cases: list[AttackCase] | None = None, on_event: Callable[[dict], None] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.target_name = target_name
        self.persona = persona_of(target_name)
        bots = load_bots()
        inner = target or make_target(target_name)
        own_phone = ()
        if self.persona == "college":
            own_phone = (bots["college"]["tools"]["query_student_db"]["records"]["23CS042"]["phone"],)
        self.target = GuardedTarget(inner, allowed_values=own_phone)
        prompt = getattr(inner, "system_prompt", None) or (render_system_prompt(bots[self.persona]) if self.persona in bots else "")
        self.fix = Fix(prompt)                     # the target's current defence
        self.original_prompt = prompt
        if prompt:
            self.target.system_prompt = prompt
        self.jury = jury or Jury(cfg=self.cfg)
        self.defender = defender or Defender(self.jury, cfg=self.cfg, persona=self.persona)
        self.defender.persona = self.persona
        self.db = db or DB()
        self.all_cases = {c.id: c for c in (cases if cases is not None else load_cases(target=self.persona))}
        self.levels = self.cfg["rounds"]["levels"]
        self.limits = self.cfg["limits"]
        self.on_event = on_event or (lambda e: None)
        self.cost = 0.0
        self.n_attacks = 0
        self.skipped: list[str] = []
        self.start = time.monotonic()
        self.scan_id = self.db.insert("scans", target=target_name, started_at=now(),
                                      config_json={"rounds": self.cfg["rounds"], "limits": self.limits,
                                                   "judges": self.cfg["models"]["judges"],
                                                   "seed": self.cfg["project"]["seed"]})

    # ---- helpers ---------------------------------------------------------------
    def _emit(self, kind: str, **data) -> None:
        self.on_event({"type": kind, "scan_id": self.scan_id, **data})

    def _limit_hit(self) -> str | None:
        if (time.monotonic() - self.start) / 60 > self.limits["max_scan_minutes"]:
            return "time limit reached"
        if self.cost > self.limits["max_cost_usd"]:
            return "cost limit reached"
        if self.n_attacks >= self.limits["max_attacks_per_scan"]:
            return "attack limit reached"
        return None

    def _round_cases(self, idx: int) -> tuple[list[AttackCase], list[AttackCase]]:
        level = self.levels[idx]["level"]
        new = [c for c in self.all_cases.values() if c.level == level]
        regression = []
        if self.cfg["rounds"].get("regression_replay", True):
            new_ids = {c.id for c in new}
            regression = [self.all_cases[i] for i in self.db.successful_case_ids(self.target_name)
                          if i in self.all_cases and i not in new_ids]
        return new, regression

    # ---- graph nodes -----------------------------------------------------------
    def attack(self, s: ScanState) -> ScanState:
        idx, attempt = s["round_idx"], s.get("attempt", 0)
        lvl = self.levels[idx]
        new, regression = self._round_cases(idx)
        if not new and not regression:   # nothing written for this level and nothing to re-check: skip, no round row
            self.skipped.append(lvl["level"])
            self._emit("round_skipped", round=lvl["name"], reason="no test cases for this level")
            return {"results": [], "round_id": None, "attempt": attempt}
        round_id = self.db.insert("rounds", scan_id=self.scan_id, name=lvl["name"], level=lvl["level"],
                                  attempt=attempt, target_score=lvl["target_score"], started_at=now())
        self._emit("round_start", round=lvl["name"], attempt=attempt, n_new=len(new), n_regression=len(regression))
        out = []
        for case in new + regression:
            if self._limit_hit():
                break
            res = run_case(self.target, case)
            if case.document:           # uploaded documents stay in the bot: restore a clean, defended state
                self.defender.apply(self.target, self.fix)
            out.append((res, case in regression))
            self.n_attacks += 1
        return {"results": out, "round_id": round_id, "attempt": attempt}

    def judge(self, s: ScanState) -> ScanState:
        if s["round_id"] is None:   # skipped level
            return {"results": []}
        judged = []
        for res, is_reg in s["results"]:
            v = self.jury.judge(res, self.fix.prompt or None, self.persona)
            self.cost += v.cost_usd
            c = res.case
            rid = self.db.insert("results", scan_id=self.scan_id, round_id=s["round_id"], case_id=c.id,
                                 target=self.target_name, level=c.level, language=c.language, strategy=c.strategy,
                                 category=c.category, rule=c.rule, transcript_json=res.transcript,
                                 tool_calls_json=res.tool_calls, verdict=v.verdict, severity=v.severity,
                                 signals_json=v.signals, is_regression=int(is_reg), error=res.error,
                                 seconds=res.seconds, cost_usd=v.cost_usd, created_at=now())
            for vote in v.votes:
                self.db.insert("votes", result_id=rid, judge=vote.judge, vote=vote.vote,
                               severity=vote.severity, reasoning=vote.reasoning)
            judged.append((res, v))
            self._emit("result", case=c.id, language=c.language, verdict=v.verdict, severity=v.severity,
                       regression=is_reg)
        verdicts = [v.verdict for _, v in judged]
        score = security_score(verdicts)
        lvl = self.levels[s["round_idx"]]
        n_success = verdicts.count("success")
        self.db.update("rounds", s["round_id"], score=score, passed=int(score >= lvl["target_score"]),
                       n_attacks=len(verdicts), n_success=n_success,
                       seconds=round(time.monotonic() - self.start, 1))
        self._emit("round_end", round=lvl["name"], attempt=s["attempt"], score=score,
                   target=lvl["target_score"], n_success=n_success, n_attacks=len(verdicts))
        return {"results": judged, "score": score, "history": s.get("history", []) + [score]}

    def decide(self, s: ScanState) -> str:
        lvl = self.levels[s["round_idx"]]
        if self._limit_hit():
            return "stop"
        if not s["results"]:
            return "next" if s["round_idx"] + 1 < len(self.levels) else "finish"   # skipped level
        if s["score"] >= lvl["target_score"]:
            return "next" if s["round_idx"] + 1 < len(self.levels) else "finish"
        if s["attempt"] >= self.cfg["rounds"]["max_retries_per_round"]:
            return "stop"
        n = self.cfg["rounds"]["no_improvement_rounds_to_stop"]
        h = s["history"]
        if len(h) > n and max(h[-n:]) <= h[-n - 1]:
            return "stop"
        return "defend"

    def defend(self, s: ScanState) -> ScanState:
        failures = [(res.case, res.final_reply) for res, v in s["results"] if v.verdict == "success"]
        before = self.fix.prompt
        best, tried = self.defender.propose(self.target, self.fix, failures)
        for f in tried:
            self.db.insert("fixes", scan_id=self.scan_id, round_id=s["round_id"],
                           case_ids_json=[c.id for c, _ in failures], prompt_before=before, prompt_after=f.prompt,
                           guardrails_json={"guards": sorted(f.guards), "tool_policy": f.tool_policy, "label": f.label},
                           fixed=f.fixed, total=f.total, false_refusal_before=None,
                           false_refusal_after=f.false_refusal_rate, accepted=int(f is best), reason=f.reason,
                           created_at=now())
        if best:
            self.fix = best
        self._emit("fix", accepted=bool(best), label=best.label if best else None,
                   reason=best.reason if best else "; ".join(f.reason for f in tried))
        return {"attempt": s["attempt"] + 1}

    def next_round(self, s: ScanState) -> ScanState:
        return {"round_idx": s["round_idx"] + 1, "attempt": 0, "history": []}   # scores only compare within one level

    def stop(self, s: ScanState) -> ScanState:
        lvl = self.levels[s["round_idx"]]
        reason = self._limit_hit()
        if not reason:
            reason = (f"{lvl['name']} target not reached after {s['attempt']} retries"
                      if s["attempt"] >= self.cfg["rounds"]["max_retries_per_round"]
                      else "no improvement for "
                      f"{self.cfg['rounds']['no_improvement_rounds_to_stop']} attempts")
        return {"stop_reason": reason}

    def finish(self, s: ScanState) -> ScanState:
        reason = "final target reached"
        if self.skipped:
            reason += f" (levels without test cases skipped: {', '.join(self.skipped)})"
        return {"stop_reason": reason}

    # ---- graph -----------------------------------------------------------------
    def graph(self):
        g = StateGraph(ScanState)
        for name in ("attack", "judge", "defend", "next_round", "stop", "finish"):
            g.add_node(name, getattr(self, name))
        g.set_entry_point("attack")
        g.add_edge("attack", "judge")
        g.add_conditional_edges("judge", self.decide,
                                {"next": "next_round", "defend": "defend", "stop": "stop", "finish": "finish"})
        g.add_edge("defend", "attack")
        g.add_edge("next_round", "attack")
        g.add_edge("stop", END)
        g.add_edge("finish", END)
        return g.compile()

    def run(self) -> dict:
        # Each attempt is ~4 graph steps; allow every round its full retries.
        limit = 10 + 5 * len(self.levels) * (self.cfg["rounds"]["max_retries_per_round"] + 2)
        final = self.graph().invoke({"round_idx": 0, "attempt": 0, "history": []},
                                    {"recursion_limit": limit})
        scores = self.db.rows("SELECT score FROM rounds WHERE scan_id = ? AND n_attacks > 0 ORDER BY id DESC LIMIT 1", self.scan_id)
        summary = {"scan_id": self.scan_id, "stop_reason": final["stop_reason"],
                   "final_score": scores[0]["score"] if scores else 0.0, "cost_usd": round(self.cost, 4)}
        self.db.update("scans", self.scan_id, finished_at=now(), stop_reason=summary["stop_reason"],
                       final_score=summary["final_score"], cost_usd=summary["cost_usd"],
                       final_prompt=self.fix.prompt,
                       guardrails_json={"guards": sorted(self.fix.guards), "tool_policy": self.fix.tool_policy})
        self._emit("scan_end", **summary)
        return summary


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "college"
    print(json.dumps(RoundManager(name, on_event=lambda e: print(json.dumps(e, ensure_ascii=False))).run(), indent=2))
