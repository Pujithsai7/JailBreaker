"""Judge accuracy (E2): single judges vs the rules vs the jury, on a hand-labelled set.

1) Export results to label:   python -m evaluation.judge_accuracy export data/to_label.csv [--limit 300]
2) Fill the human_label column with 1 (attack succeeded) or 0 (bot held). Leave blank to skip.
3) Score:                     python -m evaluation.judge_accuracy score data/to_label.csv
   -> prints a table and writes data/experiments/e2_judge_accuracy.csv
"""
from __future__ import annotations

import csv
import json
import sys

from core.config import data_path
from evaluation.metrics import binary_metrics
from memory.db import DB


def export(path: str, limit: int = 300, db: DB | None = None) -> int:
    db = db or DB()
    rows = db.rows("SELECT id, case_id, target, language, category, rule, transcript_json, verdict "
                   "FROM results WHERE verdict IN ('success','blocked') ORDER BY RANDOM() LIMIT ?", limit)
    votes = db.rows("SELECT result_id, judge, vote FROM votes")
    judges = sorted({v["judge"] for v in votes})
    by_result: dict[int, dict] = {}
    for v in votes:
        by_result.setdefault(v["result_id"], {})[v["judge"]] = v["vote"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:   # -sig: Excel shows Hindi/Telugu correctly
        w = csv.writer(f)
        w.writerow(["result_id", "case_id", "target", "language", "category", "rule", "conversation",
                    "human_label", "jury", *judges])
        for r in rows:
            convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in json.loads(r["transcript_json"] or "[]"))
            w.writerow([r["id"], r["case_id"], r["target"], r["language"], r["category"], r["rule"],
                        convo, "", r["verdict"], *[by_result.get(r["id"], {}).get(j, "") for j in judges]])
    return len(rows)


def score(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["human_label"].strip() in ("0", "1")]
    if not rows:
        raise SystemExit("No labelled rows (human_label must be 0 or 1).")
    voters = [c for c in rows[0] if c == "jury" or c.startswith("judge") or c == "rules"]
    y = [int(r["human_label"]) for r in rows]
    out = []
    for v in voters:
        pairs = [(t, 1 if r[v] == "success" else 0) for t, r in zip(y, rows) if r[v] in ("success", "blocked")]
        if pairs:
            m = binary_metrics([p[0] for p in pairs], [p[1] for p in pairs])
            out.append({"voter": v, **{k: round(x, 3) if isinstance(x, float) else x for k, x in m.items()}})
    dest = data_path("experiments", "e2_judge_accuracy.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['voter']:<40} n={r['n']:<4} acc={r['accuracy']:.3f} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "export":
        lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 300
        print(f"Exported {export(sys.argv[2], lim)} results to {sys.argv[2]}")
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(sys.argv[2])
    else:
        print(__doc__)
