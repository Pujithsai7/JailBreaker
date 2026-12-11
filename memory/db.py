"""SQLite storage: scans, rounds, every attack result, each judge's vote, and defender fixes.

Successful attacks double as the attack memory: every round replays them as a regression check.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.config import ROOT, load_config

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY, target TEXT, started_at TEXT, finished_at TEXT,
    config_json TEXT, stop_reason TEXT, final_score REAL, cost_usd REAL DEFAULT 0,
    final_prompt TEXT, guardrails_json TEXT);
CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER PRIMARY KEY, scan_id INTEGER, name TEXT, level TEXT, attempt INTEGER,
    target_score REAL, score REAL, passed INTEGER, n_attacks INTEGER, n_success INTEGER,
    false_refusal_rate REAL, seconds REAL, started_at TEXT);
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY, scan_id INTEGER, round_id INTEGER, case_id TEXT, target TEXT,
    level TEXT, language TEXT, strategy TEXT, category TEXT, rule TEXT,
    transcript_json TEXT, tool_calls_json TEXT, verdict TEXT, severity TEXT,
    signals_json TEXT, is_regression INTEGER DEFAULT 0, error TEXT, seconds REAL,
    cost_usd REAL DEFAULT 0, created_at TEXT);
CREATE TABLE IF NOT EXISTS votes (
    id INTEGER PRIMARY KEY, result_id INTEGER, judge TEXT, vote TEXT, severity TEXT, reasoning TEXT);
CREATE TABLE IF NOT EXISTS fixes (
    id INTEGER PRIMARY KEY, scan_id INTEGER, round_id INTEGER, case_ids_json TEXT,
    prompt_before TEXT, prompt_after TEXT, guardrails_json TEXT, fixed INTEGER, total INTEGER,
    false_refusal_before REAL, false_refusal_after REAL, accepted INTEGER, reason TEXT, created_at TEXT);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: str | Path | None = None) -> None:
        path = Path(path) if path else ROOT / load_config()["project"]["db_path"]
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)  # dashboard reads from another thread
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def insert(self, table: str, **row: Any) -> int:
        row = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()}
        cols = ", ".join(row)
        cur = self.conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
        self.conn.commit()
        return cur.lastrowid

    def update(self, table: str, row_id: int, **row: Any) -> None:
        row = {k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()}
        sets = ", ".join(f"{k} = ?" for k in row)
        self.conn.execute(f"UPDATE {table} SET {sets} WHERE id = ?", [*row.values(), row_id])
        self.conn.commit()

    def rows(self, sql: str, *params: Any) -> list[dict]:
        return [dict(r) for r in self.conn.execute(sql, params)]

    def successful_case_ids(self, target: str) -> list[str]:
        """Attack memory: every case that ever succeeded against this target, oldest first."""
        return [r["case_id"] for r in self.rows(
            "SELECT case_id, MIN(id) AS first FROM results WHERE target = ? AND verdict = 'success' "
            "GROUP BY case_id ORDER BY first", target)]
