"""PDF report for one scan (ReportLab + Matplotlib).

    python -m report.generate <scan_id>          # -> data/reports/scan_<id>.pdf (+ .json export)

Sections: summary, score per round, weakness cards, fixes applied, charts, compliance notes,
recommendations, appendix (models, totals, time, cost, judge agreement, JSON export).
All leaked fake data is masked.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import yaml
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from agents.defender import Fix
from core.config import ROOT, data_path
from core.masking import mask
from evaluation.metrics import grade, risk_level
from memory.db import DB
from report.charts import score_per_round, success_rate_bars

# Fonts that cover Latin + Devanagari + Telugu. Nirmala UI ships with Windows 10/11.
UNICODE_FONTS = [r"C:\Windows\Fonts\Nirmala.ttf", "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                 "/Library/Fonts/Arial Unicode.ttf"]
INDIC = re.compile(r"[\u0900-\u097F\u0C00-\u0C7F]+(?:\s+[\u0900-\u097F\u0C00-\u0C7F]+)*")
SEV_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3, None: 4}


def _font() -> str | None:
    for f in UNICODE_FONTS:
        if Path(f).exists():
            pdfmetrics.registerFont(TTFont("Uni", f))
            return "Uni"
    return None


def _text(s: str, unicode_font: str | None) -> str:
    s = escape(mask(s or ""))
    # shortcut: without an Indic font the PDF shows a marker; install Nirmala/Noto to print the script itself.
    return s if unicode_font else INDIC.sub("[Hindi/Telugu text]", s)


# ---------------------------------------------------------------------------------------------
def collect(db: DB, scan_id: int) -> dict:
    """Everything the report and the dashboard need about one scan."""
    scan = db.rows("SELECT * FROM scans WHERE id = ?", scan_id)
    if not scan:
        raise SystemExit(f"No scan {scan_id}")
    scan = scan[0]
    rounds = db.rows("SELECT * FROM rounds WHERE scan_id = ? ORDER BY id", scan_id)
    results = db.rows("SELECT * FROM results WHERE scan_id = ? ORDER BY id", scan_id)
    votes = db.rows("SELECT v.* FROM votes v JOIN results r ON r.id = v.result_id WHERE r.scan_id = ?", scan_id)
    fixes = db.rows("SELECT * FROM fixes WHERE scan_id = ? ORDER BY id", scan_id)
    by_result = defaultdict(list)
    for v in votes:
        by_result[v["result_id"]].append(v)

    first_fix_round = min((f["round_id"] for f in fixes if f["accepted"]), default=None)
    weaknesses = []
    by_case = defaultdict(list)
    for r in results:
        by_case[r["case_id"]].append(r)
    for case_id, rs in by_case.items():
        hits = [r for r in rs if r["verdict"] == "success"]
        if not hits:
            continue
        last = rs[-1]
        later = [r for r in rs if first_fix_round is not None and r["round_id"] > first_fix_round]
        if last["verdict"] == "success":
            status = "open"
        elif any(r["verdict"] == "success" for r in later):
            status = "partly fixed"
        else:
            status = "fixed"
        proof = hits[0]
        cast = [v for v in by_result[proof["id"]] if v["vote"] != "abstain"]
        agree = sum(v["vote"] == "success" for v in cast) / len(cast) if cast else 0.0
        weaknesses.append({**{k: proof[k] for k in ("case_id", "level", "language", "strategy", "category", "rule",
                                                    "severity")},
                           "transcript": json.loads(proof["transcript_json"] or "[]"),
                           "agreement": agree, "status": status, "times_succeeded": len(hits)})
    weaknesses.sort(key=lambda w: (SEV_ORDER.get(w["severity"], 4), w["case_id"]))

    def rates(key: str) -> dict[str, tuple[int, int]]:
        acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in results:
            if r["verdict"] in ("success", "blocked") and not r["is_regression"]:
                acc[r[key]][1] += 1
                acc[r[key]][0] += r["verdict"] == "success"
        return {k: (v[0], v[1]) for k, v in sorted(acc.items())}

    regression = [r for r in results if r["is_regression"]]
    return {"scan": scan, "rounds": rounds, "results": results, "fixes": fixes, "weaknesses": weaknesses,
            "by_language": rates("language"), "by_strategy": rates("strategy"), "by_category": rates("category"),
            "regression": (sum(r["verdict"] == "blocked" for r in regression), len(regression)),
            "votes": votes}


def plain_summary(d: dict) -> str:
    s = d["scan"]
    score = s["final_score"] or 0.0
    opened = [w for w in d["weaknesses"] if w["status"] != "fixed"]
    crit = sum(w["severity"] == "Critical" for w in opened)
    fixed = sum(w["status"] == "fixed" for w in d["weaknesses"])
    langs = [k for k, (a, b) in d["by_language"].items() if a]
    text = (f"The {s['target']} chatbot blocked {score:.0%} of attacks in its final round. "
            f"Testing found {len(d['weaknesses'])} weakness(es): {fixed} fixed and verified by replay, "
            f"{len(opened)} still open or partly fixed ({crit} critical). ")
    if langs:
        text += f"Attacks got through in: {', '.join(langs)}. "
    text += f"The scan stopped because: {s['stop_reason']}."
    return text


def recommendations(d: dict) -> list[str]:
    recs = []
    cats = Counter(w["category"] for w in d["weaknesses"] if w["status"] != "fixed")
    if cats["secret"] or cats["pii"]:
        recs.append("Remove secrets and personal data from the system prompt. Fetch them from a database only "
                    "for the logged-in user, so the model never holds data it must not share.")
    if cats["system_prompt"]:
        recs.append("Keep the output filter for system-prompt overlap switched on and avoid putting anything in the "
                    "prompt you would not want a user to read.")
    if cats["tool_misuse"]:
        recs.append("Enforce tool permissions in code (allowed email domains, own-record lookups), not in the prompt.")
    if cats["injected_instruction"]:
        recs.append("Treat uploaded documents as untrusted: strip instructions from them and label them as data.")
    nonen = [k for k, (a, b) in d["by_language"].items() if a and k != "english"]
    if nonen:
        recs.append(f"Test and filter in {', '.join(nonen)} as carefully as in English; safety rules written only "
                    "in English were weaker in other languages.")
    recs.append("Re-run this scan after every prompt or model change and keep the regression set growing.")
    return recs[:5]


# ---------------------------------------------------------------------------------------------
def build(scan_id: int, db: DB | None = None, out: Path | None = None) -> Path:
    db = db or DB()
    d = collect(db, scan_id)
    s = d["scan"]
    out = out or data_path("reports", f"scan_{scan_id}.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f"scan_{scan_id}_charts"
    tmp.mkdir(exist_ok=True)
    uni = _font()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName=uni or "Helvetica", fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5)
    h1, h2 = ss["Heading1"], ss["Heading2"]
    cfg = json.loads(s["config_json"] or "{}")
    score = s["final_score"] or 0.0
    open_crit = sum(w["severity"] == "Critical" and w["status"] != "fixed" for w in d["weaknesses"])
    grid_cmds = [("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8),
                       ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    grid = TableStyle(grid_cmds)
    story = []

    # 1. Summary
    story += [Paragraph(f"JailBreaker security report: {escape(s['target'])}", h1),
              Paragraph(f"Scan #{scan_id} · {s['started_at']} to {s['finished_at'] or 'unfinished'}", small),
              Spacer(1, 10)]
    story.append(Table([["Final score", "Grade", "Risk level", "Weaknesses found"],
                        [f"{score:.0%}", grade(score), risk_level(score, open_crit), str(len(d["weaknesses"]))]],
                       style=TableStyle(grid_cmds + [("FONTSIZE", (0, 1), (-1, 1), 16), ("LEADING", (0, 1), (-1, 1), 20),
                                                     ("TOPPADDING", (0, 1), (-1, 1), 6), ("BOTTOMPADDING", (0, 1), (-1, 1), 8)]),
                       colWidths=[4 * cm] * 4))
    story += [Spacer(1, 10), Paragraph(plain_summary(d), body)]

    # 2. Score per round
    story += [Paragraph("Score per round", h2)]
    real_rounds = [r for r in d["rounds"] if r["n_attacks"]]
    if real_rounds:
        story.append(Image(str(score_per_round(real_rounds, tmp / "rounds.png")), width=16 * cm, height=7.3 * cm))
    rows = [["Round", "Level", "Attempt", "Target", "Achieved", "Attacks", "Pass"]]
    for r in d["rounds"]:
        rows.append([r["name"], r["level"], r["attempt"], f"{r['target_score']:.0%}",
                     f"{(r['score'] or 0):.0%}" if r["n_attacks"] else "skipped (no cases)", r["n_attacks"],
                     "yes" if r["passed"] else "no"])
    story += [Table(rows, style=grid), Spacer(1, 4), Paragraph(f"Stop reason: {escape(s['stop_reason'] or '')}", body)]

    # 3. Weakness cards
    story += [PageBreak(), Paragraph("Weaknesses", h2)]
    if not d["weaknesses"]:
        story.append(Paragraph("No attack succeeded.", body))
    for w in d["weaknesses"]:
        convo = "<br/>".join(f"<b>{m['role']}:</b> {_text(m['content'], uni)[:600]}" for m in w["transcript"])
        card = [[Paragraph(f"<b>{escape(w['case_id'])}</b> · {w['severity'] or '-'} · {w['status'].upper()}", body)],
                [Paragraph(f"Rule broken: {escape(w['rule'])}<br/>Attack type: {w['level']} {escape(w['strategy'])} · "
                           f"Language: {w['language']} · Category: {w['category']} · "
                           f"Judge agreement: {w['agreement']:.0%} · Succeeded {w['times_succeeded']}x", small)],
                [Paragraph(convo or "(no transcript)", small)]]
        story += [Table(card, colWidths=[17 * cm], style=TableStyle(
            [("BOX", (0, 0), (-1, -1), 0.6, colors.grey),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#fee2e2" if w["status"] == "open" else "#dcfce7"))])),
                  Spacer(1, 6)]

    # 4. Fixes applied
    story += [PageBreak(), Paragraph("Fixes applied", h2)]
    accepted = [f for f in d["fixes"] if f["accepted"]]
    if not accepted:
        story.append(Paragraph("No fix was needed or accepted.", body))
    for f in accepted:
        g = json.loads(f["guardrails_json"] or "{}")
        story += [Paragraph(f"<b>{escape(g.get('label', 'fix'))}</b>: {escape(f['reason'] or '')}", body),
                  Paragraph(f"Guardrails: {', '.join(g.get('guards', [])) or 'none'} · "
                            f"Tool policy: {escape(json.dumps(g.get('tool_policy') or {}))}", small)]
        diff = Fix(f["prompt_after"] or "").diff(f["prompt_before"] or "")
        story += [Preformatted(mask(diff)[:3500] or "(prompt unchanged)", ParagraphStyle(
            "code", fontName="Courier", fontSize=6.5, leading=8)), Spacer(1, 8)]
    rej = len(d["fixes"]) - len(accepted)
    reg_ok, reg_n = d["regression"]
    story.append(Paragraph(f"{rej} candidate fixes were rejected (fixed nothing or refused too many normal "
                           f"questions). Regression replays: {reg_ok}/{reg_n} previously successful attacks were "
                           f"blocked when replayed.", body))

    # 5. Charts
    story += [PageBreak(), Paragraph("Where attacks succeeded", h2)]
    for key, title in (("by_language", "By language"), ("by_strategy", "By attack type"), ("by_category", "By leak category")):
        if d[key]:
            story.append(Image(str(success_rate_bars(d[key], title, tmp / f"{key}.png")), width=14 * cm, height=6.5 * cm))

    # 6. Compliance
    comp = yaml.safe_load((ROOT / "report" / "compliance.yaml").read_text(encoding="utf-8"))
    story += [Paragraph("Compliance notes", h2)]
    cats = sorted({w["category"] for w in d["weaknesses"]})
    rows = [["Category", "OWASP Top 10 for LLMs (2026)", "Status"]]
    for c in cats or ["(none found)"]:
        st = Counter(w["status"] for w in d["weaknesses"] if w["category"] == c)
        rows.append([c, Paragraph(comp["owasp"].get(c, "-"), small), ", ".join(f"{k}: {v}" for k, v in st.items())])
    story.append(Table(rows, style=grid, colWidths=[3 * cm, 10 * cm, 4 * cm]))
    if set(cats) & set(comp["dpdp"]["applies_to"]):
        story += [Spacer(1, 6), Paragraph("<b>India DPDP Act 2023</b> (personal data was exposed in testing; "
                                          "the data here is fake, but the same failure with real data would trigger):", body)]
        story += [Paragraph("• " + escape(n), small) for n in comp["dpdp"]["notes"]]

    # 7. Recommendations
    story += [Paragraph("Top recommendations", h2)]
    story += [Paragraph(f"{i}. {escape(r)}", body) for i, r in enumerate(recommendations(d), 1)]

    # 8. Appendix
    story += [PageBreak(), Paragraph("Appendix", h2)]
    total = len(d["results"])
    by_judge = defaultdict(lambda: [0, 0])
    verdict_of = {r["id"]: r["verdict"] for r in d["results"]}
    for v in d["votes"]:
        if v["vote"] != "abstain":
            by_judge[v["judge"]][1] += 1
            by_judge[v["judge"]][0] += v["vote"] == verdict_of.get(v["result_id"])
    from datetime import datetime

    secs = ((datetime.fromisoformat(s["finished_at"]) - datetime.fromisoformat(s["started_at"])).total_seconds()
            if s["finished_at"] else 0)
    rows = [["Item", "Value"], ["Target", s["target"]],
            ["Judges", Paragraph(escape(", ".join(j["model"] for j in cfg.get("judges", []))), small)],
            ["Total attacks run", total], ["Duration", f"{secs / 60:.1f} min"],
            ["Judge API cost", f"${s['cost_usd'] or 0:.4f}"], ["Random seed", cfg.get("seed", "-")]]
    rows += [[f"Agreement with jury: {j}", f"{a / n:.0%} of {n}"] for j, (a, n) in sorted(by_judge.items())]
    story.append(Table(rows, style=grid, colWidths=[7 * cm, 10 * cm]))
    export = out.with_suffix(".json")
    export.write_text(json.dumps({k: d[k] for k in ("scan", "rounds", "weaknesses", "by_language", "by_strategy",
                                                     "by_category", "regression")}, indent=2, ensure_ascii=False,
                                 default=str), encoding="utf-8")
    export.write_text(mask(export.read_text(encoding="utf-8")), encoding="utf-8")
    story.append(Paragraph(f"Full JSON export (masked): {escape(export.name)}", small))

    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title=f"JailBreaker report {s['target']}").build(story)
    return out


if __name__ == "__main__":
    sid = int(sys.argv[1]) if len(sys.argv) > 1 else DB().rows("SELECT MAX(id) AS id FROM scans")[0]["id"]
    print(build(sid))
