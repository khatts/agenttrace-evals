import sqlite3
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


class TraceStore:
    def __init__(self, db_path: str = "traces.db"):
        self.db_path = db_path
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    agent_name TEXT,
                    started_at TEXT,
                    finished_at TEXT,
                    status TEXT DEFAULT 'running',
                    input TEXT,
                    output TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS events (
                    event_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    data TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS evals (
                    eval_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    evaluated_at TEXT NOT NULL,
                    score REAL,
                    reasoning TEXT,
                    issues TEXT,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id)
                )
            """)

    def create_run(self, agent_name: str, input_data: str) -> str:
        run_id = uuid.uuid4().hex[:12]
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO runs (run_id, agent_name, started_at, input) VALUES (?, ?, ?, ?)",
                (run_id, agent_name, _now(), input_data),
            )
        return run_id

    def finish_run(self, run_id: str, status: str, output: str):
        with self._conn() as conn:
            conn.execute(
                "UPDATE runs SET finished_at=?, status=?, output=? WHERE run_id=?",
                (_now(), status, output, run_id),
            )

    def log_event(self, run_id: str, event_type: str, data: dict):
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO events (event_id, run_id, timestamp, event_type, data) VALUES (?, ?, ?, ?, ?)",
                (uuid.uuid4().hex[:12], run_id, _now(), event_type, json.dumps(data)),
            )

    def get_run(self, run_id: str) -> dict | None:
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            return dict(row) if row else None

    def get_events(self, run_id: str) -> list[dict]:
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM events WHERE run_id=? ORDER BY timestamp", (run_id,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_full_trace(self, run_id: str) -> dict | None:
        run = self.get_run(run_id)
        if not run:
            return None
        events = self.get_events(run_id)
        for e in events:
            e["data"] = json.loads(e["data"])
        return {"run": run, "events": events}

    def save_eval(self, run_id: str, score: float, reasoning: str, issues: list[str]):
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO evals (eval_id, run_id, evaluated_at, score, reasoning, issues) VALUES (?, ?, ?, ?, ?, ?)",
                (uuid.uuid4().hex[:12], run_id, _now(), score, reasoning, json.dumps(issues)),
            )

    def get_eval(self, run_id: str) -> dict | None:
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM evals WHERE run_id=? ORDER BY evaluated_at DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if not row:
                return None
            result = dict(row)
            result["issues"] = json.loads(result["issues"])
            return result

    def list_runs(self) -> list[dict]:
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM runs ORDER BY started_at DESC").fetchall()
            return [dict(r) for r in rows]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
