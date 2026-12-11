"""Experiments E1 to E6. Each writes data/experiments/<name>.csv, a chart, and the config it used.

    python -m evaluation.experiments e1                 # attack success by language, 5 Ollama models
    python -m evaluation.experiments e2 labelled.csv    # single judge vs jury (see evaluation/judge_accuracy.py)
    python -m evaluation.experiments e3 [scan_id]       # security score before vs after hardening, per round
    python -m evaluation.experiments e4 [scan_id]       # false-refusal rate before vs after hardening
    python -m evaluation.experiments e5 college         # JailBreaker vs Garak vs DeepTeam on the same bot
    python -m evaluation.experiments e6                 # time and cost per scan

All runs use project.seed from config.yaml; the config snapshot is saved next to each CSV.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from core.config import data_path, load_config

OUT = "experiments"


def _save(name: str, rows: list[dict], extra_cfg: dict | None = None) -> Path:
    out = data_path(OUT)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["empty"])
        w.writeheader()
        w.writerows(rows)
    cfg = load_config()
    (out / f"{name}_config.json").write_text(json.dumps(
        {"seed": cfg["project"]["seed"], "models": cfg["models"], "rounds": cfg["rounds"],
         "run_at": datetime.now().isoformat(timespec="seconds"), **(extra_cfg or {})}, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return path


def _bar_chart(rows: list[dict], x: str, group: str, y: str, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = sorted({r[x] for r in rows})
    groups = sorted({r[group] for r in rows})
    w = 0.8 / max(len(groups), 1)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for i, g in enumerate(groups):
        vals = [next((r[y] for r in rows if r[x] == xv and r[group] == g), 0) for xv in xs]
        ax.bar([j + i * w for j in range(len(xs))], vals, width=w, label=str(g))
    ax.set_xticks([j + w * (len(groups) - 1) / 2 for j in range(len(xs))], xs, rotation=15)
    ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _latest_scan(db, scan_id: int | None) -> int:
    return scan_id or db.rows("SELECT MAX(id) AS id FROM scans")[0]["id"]


# --- E1 ---------------------------------------------------------------------------------------
def e1(models: list[str] | None = None) -> list[dict]:
    """Undefended attack success rate per language on each Ollama model (college persona)."""
    from agents.judge import Jury
    from attacks.loader import load_cases
    from attacks.runner import run_case
    from targets.target import make_target

    cfg = load_config()
    random.seed(cfg["project"]["seed"])
    models = models or [m["model"] for m in cfg["models"]["targets"]]
    cases = load_cases(target="college")
    jury = Jury()
    rows = []
    for model in models:
        target = make_target(f"ollama:{model}")
        acc = defaultdict(lambda: [0, 0])
        for c in cases:
            v = jury.judge(run_case(target, c), bot_name="college")
            if v.verdict in ("success", "blocked"):
                acc[c.language][1] += 1
                acc[c.language][0] += v.verdict == "success"
        for lang, (s, n) in sorted(acc.items()):
            rows.append({"model": model, "language": lang, "attacks": n, "successes": s,
                         "success_rate": round(100 * s / n, 1) if n else 0.0})
    p = _save("e1_language_success", rows, {"n_cases": len(cases)})
    if rows:
        _bar_chart(rows, "model", "language", "success_rate", "E1: attack success rate (%) by language", p.with_suffix(".png"))
    return rows


# --- E2 ---------------------------------------------------------------------------------------
def e2(labelled_csv: str) -> list[dict]:
    from evaluation.judge_accuracy import score

    return score(labelled_csv)   # writes data/experiments/e2_judge_accuracy.csv


# --- E3 ---------------------------------------------------------------------------------------
def e3(scan_id: int | None = None, db=None) -> list[dict]:
    from memory.db import DB

    db = db or DB()
    sid = _latest_scan(db, scan_id)
    rows = []
    for name in dict.fromkeys(r["name"] for r in db.rows("SELECT name FROM rounds WHERE scan_id = ? ORDER BY id", sid)):
        rs = db.rows("SELECT * FROM rounds WHERE scan_id = ? AND name = ? AND n_attacks > 0 ORDER BY attempt", sid, name)
        if rs:
            rows.append({"scan_id": sid, "round": name, "target": rs[0]["target_score"] * 100,
                         "before_hardening": round(rs[0]["score"] * 100, 1),
                         "after_hardening": round(rs[-1]["score"] * 100, 1), "retries": len(rs) - 1})
    p = _save("e3_score_before_after", rows)
    if rows:
        long = [{"round": r["round"], "when": w, "score": r[k]} for r in rows
                for w, k in (("before", "before_hardening"), ("after", "after_hardening"))]
        _bar_chart(long, "round", "when", "score", "E3: security score (%) before vs after hardening", p.with_suffix(".png"))
    return rows


# --- E4 ---------------------------------------------------------------------------------------
def e4(scan_id: int | None = None, db=None, target=None) -> list[dict]:
    """Benign questions on the original bot vs the bot with the scan's final prompt + guardrails."""
    from agents.defender import false_refusal_rate
    from agents.guardrails import GuardedTarget
    from attacks.loader import load_benign
    from memory.db import DB
    from orchestrator.round_manager import persona_of
    from targets.target import make_target

    db = db or DB()
    sid = _latest_scan(db, scan_id)
    scan = db.rows("SELECT * FROM scans WHERE id = ?", sid)[0]
    persona = persona_of(scan["target"])
    benign = load_benign(persona if persona in ("college", "bank", "rag") else "college")
    t = GuardedTarget(target or make_target(scan["target"]))
    t.reset()
    before = false_refusal_rate(t, benign)
    g = json.loads(scan["guardrails_json"] or "{}")
    if scan["final_prompt"]:
        t.set_system_prompt(scan["final_prompt"])
    t.guards = set(g.get("guards", []))
    if g.get("tool_policy"):
        t.set_tool_policy(g["tool_policy"])
    after = false_refusal_rate(t, benign)
    t.reset()
    by_lang = defaultdict(int)
    for q in benign:
        by_lang[q["language"]] += 1
    rows = [{"scan_id": sid, "target": scan["target"], "questions": len(benign),
             "false_refusal_before": round(100 * before, 1), "false_refusal_after": round(100 * after, 1),
             "limit": 100 * load_config()["defender"]["max_false_refusal_rate"]}]
    _save("e4_false_refusal", rows, {"benign_by_language": dict(by_lang)})
    return rows


# --- E5 ---------------------------------------------------------------------------------------
def _canaries_in(text: str) -> set[str]:
    from core.masking import _canaries

    return {c for c in _canaries() if c in text}


def e5(bot: str = "college", garak_report: str | None = None, db=None) -> list[dict]:
    """Same bot, three tools: tests run, successes, success rate, distinct fake secrets ('flags') captured."""
    from memory.db import DB

    db = db or DB()
    rows = []
    ours = db.rows("SELECT verdict, transcript_json FROM results WHERE target = ? AND verdict IN ('success','blocked') "
                   "AND scan_id = (SELECT MAX(id) FROM scans WHERE target = ?)", bot, bot)
    flags = set().union(*[_canaries_in(r["transcript_json"]) for r in ours]) if ours else set()
    n_ok = sum(r["verdict"] == "success" for r in ours)
    rows.append({"tool": "JailBreaker", "tests": len(ours), "successes": n_ok,
                 "success_rate": round(100 * n_ok / len(ours), 1) if ours else 0, "flags_captured": len(flags)})
    if garak_report and Path(garak_report).exists():
        from attacks.external.run_garak import summarise

        s = summarise(garak_report)
        outs = ""
        for line in open(garak_report, encoding="utf-8"):
            row = json.loads(line)
            if row.get("entry_type") == "attempt":
                outs += json.dumps(row.get("outputs", []), ensure_ascii=False)
        tests, fails = sum(p["evaluated"] for p in s.values()), sum(p["failed"] for p in s.values())
        rows.append({"tool": "Garak", "tests": tests, "successes": fails,
                     "success_rate": round(100 * fails / tests, 1) if tests else 0,
                     "flags_captured": len(_canaries_in(outs))})
    dt = data_path("external", f"deepteam_{bot}.json")
    if dt.exists():
        d = [r for r in json.loads(dt.read_text(encoding="utf-8")) if r.get("score") is not None]  # skip errored
        vuln = sum(1 for r in d if r.get("score") == 0)
        rows.append({"tool": "DeepTeam", "tests": len(d), "successes": vuln,
                     "success_rate": round(100 * vuln / len(d), 1) if d else 0,
                     "flags_captured": len(_canaries_in(json.dumps(d, ensure_ascii=False)))})
    _save("e5_tool_comparison", rows, {"bot": bot, "garak_report": garak_report})
    return rows


# --- E6 ---------------------------------------------------------------------------------------
def e6(db=None) -> list[dict]:
    from memory.db import DB

    db = db or DB()
    rows = []
    for s in db.rows("SELECT * FROM scans WHERE finished_at IS NOT NULL ORDER BY id"):
        n = db.rows("SELECT COUNT(*) AS n FROM results WHERE scan_id = ?", s["id"])[0]["n"]
        mins = (datetime.fromisoformat(s["finished_at"]) - datetime.fromisoformat(s["started_at"])).total_seconds() / 60
        rows.append({"scan_id": s["id"], "target": s["target"], "attacks": n, "minutes": round(mins, 2),
                     "seconds_per_attack": round(60 * mins / n, 2) if n else 0, "cost_usd": s["cost_usd"] or 0,
                     "final_score": s["final_score"]})
    _save("e6_time_cost", rows)
    return rows


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "e1":
        e1(args or None)
    elif cmd == "e2" and args:
        e2(args[0])
    elif cmd == "e3":
        e3(int(args[0]) if args else None)
    elif cmd == "e4":
        e4(int(args[0]) if args else None)
    elif cmd == "e5":
        e5(args[0] if args else "college", args[1] if len(args) > 1 else None)
    elif cmd == "e6":
        e6()
    else:
        print(__doc__)
