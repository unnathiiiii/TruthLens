"""storage.py -- tiny SQLite store for past checks (feeds the dashboard)."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

DB_PATH = os.getenv("TRUTHLENS_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "history.db"))


def _conn() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init() -> None:
    with closing(_conn()) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                risk_label TEXT,
                risk_score REAL,
                payload TEXT NOT NULL,
                thumb TEXT
            )""")


def save_run(kind: str, title: str, result: dict, thumb: str | None = None) -> dict:
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    risk = result.get("risk") or {}
    if kind == "compare":  # the headline number for a comparison is its riskiest candidate
        scored = [c["risk"] for c in result.get("candidates", []) if c.get("risk")]
        if scored:
            risk = max(scored, key=lambda r: r["score"])
    with closing(_conn()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO runs (created_at, kind, title, risk_label, risk_score, payload, thumb) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (created, kind, title, risk.get("label"), risk.get("score"), json.dumps(result), thumb),
        )
        return {"id": cur.lastrowid, "created_at": created}


def list_runs(limit: int = 50) -> list[dict]:
    with closing(_conn()) as conn:
        rows = conn.execute(
            "SELECT id, created_at, kind, title, risk_label, risk_score "
            "FROM runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def get_run(run_id: int) -> dict | None:
    with closing(_conn()) as conn:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        return None
    result = json.loads(row["payload"])
    result.update(id=row["id"], created_at=row["created_at"])
    return {"id": row["id"], "created_at": row["created_at"], "kind": row["kind"],
            "title": row["title"], "result": result, "thumb": row["thumb"]}


def delete_run(run_id: int) -> bool:
    with closing(_conn()) as conn, conn:
        return conn.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount > 0


def clear() -> int:
    with closing(_conn()) as conn, conn:
        return conn.execute("DELETE FROM runs").rowcount


def stats() -> dict:
    with closing(_conn()) as conn:
        total = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        by_kind = {r["kind"]: r["n"] for r in conn.execute(
            "SELECT kind, COUNT(*) AS n FROM runs GROUP BY kind")}
        by_risk = {(r["risk_label"] or "UNKNOWN"): r["n"] for r in conn.execute(
            "SELECT risk_label, COUNT(*) AS n FROM runs GROUP BY risk_label")}
        avg = conn.execute("SELECT AVG(risk_score) FROM runs WHERE risk_score IS NOT NULL").fetchone()[0]
        last = conn.execute("SELECT MAX(created_at) FROM runs").fetchone()[0]
    return {"total": total, "by_kind": by_kind,
            "by_risk": {"LOW": by_risk.get("LOW", 0), "MEDIUM": by_risk.get("MEDIUM", 0),
                        "HIGH": by_risk.get("HIGH", 0)},
            "avg_risk": None if avg is None else round(avg, 4), "last_at": last}
