"""Per-user persistent memory on SQLite.

Two stores:
  * episodic  - `entries`: one row per logged day (the raw material for analysis)
  * semantic  - `facts`: durable "facts about me" with provenance, timestamps and a
                supersede/retract history (never hard-deleted), plus an append-only
                `memory_events` audit log.
Agent runs are stored in `runs` so a fact's provenance can point at the exact
tool output that justified it.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable, Optional

from .models import Entry, Fact

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    user_id TEXT NOT NULL,
    date TEXT NOT NULL,
    data TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, date)
);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    subject TEXT NOT NULL,
    statement TEXT NOT NULL,
    value TEXT NOT NULL DEFAULT '{}',
    source TEXT NOT NULL,
    provenance TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'active',
    supersedes_id INTEGER,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS facts_user ON facts(user_id, status);
CREATE TABLE IF NOT EXISTS memory_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    fact_id INTEGER,
    action TEXT NOT NULL,
    detail TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS flags (
    user_id TEXT NOT NULL,
    date TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, date)
);
CREATE TABLE IF NOT EXISTS profiles (
    user_id TEXT PRIMARY KEY,
    data TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS context_days (
    user_id TEXT NOT NULL,
    date TEXT NOT NULL,
    data TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, date)
);
CREATE TABLE IF NOT EXISTS cycle_starts (
    user_id TEXT NOT NULL,
    date TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, date)
);
CREATE TABLE IF NOT EXISTS evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    source TEXT NOT NULL,
    ext_id TEXT NOT NULL,
    data TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (user_id, source, ext_id)
);
CREATE TABLE IF NOT EXISTS hypotheses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    key TEXT NOT NULL,
    tier INTEGER NOT NULL,
    status TEXT NOT NULL,
    data TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (user_id, key)
);
CREATE TABLE IF NOT EXISTS interventions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    key TEXT NOT NULL,
    layer INTEGER NOT NULL,
    status TEXT NOT NULL,
    data TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (user_id, key)
);
CREATE TABLE IF NOT EXISTS intake_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    date TEXT NOT NULL,
    field TEXT NOT NULL,
    question TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    answer TEXT,
    created_at TEXT NOT NULL,
    UNIQUE (user_id, date, field)
);
CREATE TABLE IF NOT EXISTS agent_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    agent TEXT NOT NULL,
    action TEXT NOT NULL,
    target TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '{}',
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS agent_log_user ON agent_log(user_id, id);
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    pw_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT,
    trace TEXT NOT NULL DEFAULT '[]',
    at TEXT NOT NULL
);
"""


# Every table holding one user's data; clear_user / purge / account deletion go through this list.
USER_TABLES = ("entries", "facts", "memory_events", "runs", "flags", "profiles", "context_days", "cycle_starts",
               "evidence", "hypotheses", "interventions", "intake_questions", "agent_log")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # ------------------------------------------------------------------ episodic
    def upsert_entry(self, user_id: str, entry: Entry) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO entries(user_id, date, data, created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(user_id, date) DO UPDATE SET data=excluded.data",
                (user_id, entry.date.isoformat(), entry.model_dump_json(), _now()),
            )
            self._conn.commit()

    def add_entries(self, user_id: str, entries: Iterable[Entry]) -> int:
        n = 0
        for e in entries:
            self.upsert_entry(user_id, e)
            n += 1
        return n

    def get_entries(
        self, user_id: str, start: Optional[str] = None, end: Optional[str] = None
    ) -> list[Entry]:
        q = "SELECT data FROM entries WHERE user_id=?"
        args: list[Any] = [user_id]
        if start:
            q += " AND date>=?"
            args.append(start)
        if end:
            q += " AND date<=?"
            args.append(end)
        q += " ORDER BY date"
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        return [Entry.model_validate_json(r["data"]) for r in rows]

    def logged_dates(self, user_id: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute("SELECT date FROM entries WHERE user_id=?", (user_id,)).fetchall()
        return {r["date"] for r in rows}

    def clear_user(self, user_id: str) -> None:
        with self._lock:
            for t in USER_TABLES:
                self._conn.execute(f"DELETE FROM {t} WHERE user_id=?", (user_id,))
            self._conn.commit()

    # ------------------------------------------------------------------ flagged days
    # Days the user marked as important to raise at their next appointment (with an optional note).
    def set_flag(self, user_id: str, date: str, note: str = "") -> dict:
        with self._lock:
            self._conn.execute(
                "INSERT INTO flags(user_id, date, note, created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(user_id, date) DO UPDATE SET note=excluded.note",
                (user_id, date, note.strip()[:300], _now()),
            )
            self._conn.commit()
        return {"date": date, "note": note.strip()[:300]}

    def clear_flag(self, user_id: str, date: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM flags WHERE user_id=? AND date=?", (user_id, date))
            self._conn.commit()
        return cur.rowcount > 0

    def flags(self, user_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT date, note FROM flags WHERE user_id=? ORDER BY date", (user_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def purge_inactive(self, older_than_hours: float) -> int:
        """Delete every user whose last write (entry, run or fact) is older than the cutoff. Public demo only."""
        cutoff = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=older_than_hours)).isoformat(timespec="seconds")
        with self._lock:
            rows = self._conn.execute(
                "SELECT user_id, MAX(t) AS last FROM ("
                " SELECT user_id, created_at AS t FROM entries UNION ALL"
                " SELECT user_id, at AS t FROM runs UNION ALL"
                " SELECT user_id, updated_at AS t FROM facts UNION ALL"
                " SELECT user_id, created_at AS t FROM flags UNION ALL"
                " SELECT user_id, at AS t FROM agent_log) GROUP BY user_id HAVING last < ?",
                (cutoff,),
            ).fetchall()
            purged = 0
            for r in rows:
                if self._conn.execute("SELECT 1 FROM users WHERE user_id=?", (r["user_id"],)).fetchone():
                    continue  # registered accounts are never purged; only anonymous demo diaries
                for t in USER_TABLES:
                    self._conn.execute(f"DELETE FROM {t} WHERE user_id=?", (r["user_id"],))
                purged += 1
            self._conn.commit()
        return purged

    # ------------------------------------------------------------------ semantic
    def _row_to_fact(self, r: sqlite3.Row) -> Fact:
        d = dict(r)
        d["value"] = json.loads(d["value"])
        d["provenance"] = json.loads(d["provenance"])
        return Fact.model_validate(d)

    def _event(self, user_id: str, fact_id: Optional[int], action: str, detail: dict) -> None:
        self._conn.execute(
            "INSERT INTO memory_events(user_id, fact_id, action, detail, at) VALUES (?,?,?,?,?)",
            (user_id, fact_id, action, json.dumps(detail), _now()),
        )

    def remember(
        self,
        user_id: str,
        category: str,
        subject: str,
        statement: str,
        source: str,
        provenance: Optional[dict] = None,
        value: Optional[dict] = None,
    ) -> Fact:
        """Insert a fact. An active fact with the same (category, subject) is superseded, not overwritten."""
        subject = subject.strip().lower()
        now = _now()
        with self._lock:
            old = self._conn.execute(
                "SELECT id FROM facts WHERE user_id=? AND category=? AND subject=? AND status='active'",
                (user_id, category, subject),
            ).fetchone()
            cur = self._conn.execute(
                "INSERT INTO facts(user_id, category, subject, statement, value, source, provenance,"
                " status, supersedes_id, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    user_id,
                    category,
                    subject,
                    statement,
                    json.dumps(value or {}),
                    source,
                    json.dumps(provenance or {}),
                    "active",
                    old["id"] if old else None,
                    now,
                    now,
                ),
            )
            new_id = cur.lastrowid
            if old:
                self._conn.execute(
                    "UPDATE facts SET status='superseded', updated_at=? WHERE id=?", (now, old["id"])
                )
                self._event(user_id, old["id"], "superseded", {"by": new_id})
            self._event(user_id, new_id, "created", {"category": category, "subject": subject, "source": source})
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM facts WHERE id=?", (new_id,)).fetchone()
        return self._row_to_fact(row)

    def retract(self, user_id: str, fact_id: int, reason: str) -> Optional[Fact]:
        now = _now()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM facts WHERE id=? AND user_id=?", (fact_id, user_id)
            ).fetchone()
            if row is None or row["status"] != "active":
                return None
            self._conn.execute("UPDATE facts SET status='retracted', updated_at=? WHERE id=?", (now, fact_id))
            self._event(user_id, fact_id, "retracted", {"reason": reason})
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM facts WHERE id=?", (fact_id,)).fetchone()
        return self._row_to_fact(row)

    def facts(self, user_id: str, category: Optional[str] = None, include_inactive: bool = False) -> list[Fact]:
        q = "SELECT * FROM facts WHERE user_id=?"
        args: list[Any] = [user_id]
        if not include_inactive:
            q += " AND status='active'"
        if category:
            q += " AND category=?"
            args.append(category)
        q += " ORDER BY id"
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        return [self._row_to_fact(r) for r in rows]

    def events(self, user_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM memory_events WHERE user_id=? ORDER BY id", (user_id,)
            ).fetchall()
        return [dict(r) | {"detail": json.loads(r["detail"])} for r in rows]

    # ------------------------------------------------------------------ runs
    def start_run(self, user_id: str, question: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO runs(user_id, question, at) VALUES (?,?,?)", (user_id, question, _now())
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def finish_run(self, run_id: int, answer: str, trace: list[dict]) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET answer=?, trace=? WHERE id=?", (answer, json.dumps(trace, default=str), run_id)
            )
            self._conn.commit()

    def get_run(self, user_id: str, run_id: int) -> Optional[dict]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM runs WHERE id=? AND user_id=?", (run_id, user_id)).fetchone()
        if r is None:
            return None
        return dict(r) | {"trace": json.loads(r["trace"])}

    # ------------------------------------------------------------------ helpers used by analysis
    def preferences(self, user_id: str) -> dict[str, Fact]:
        return {f.subject: f for f in self.facts(user_id, category="preference")}

    # ================================================================== shared agent memory
    # Every agent reads and writes the same store. Each write goes through `log()` so the
    # agent_log says which agent wrote what, and why (the "blackboard" audit trail).
    def log(self, user_id: str, agent: str, action: str, target: str, detail: Optional[dict] = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO agent_log(user_id, agent, action, target, detail, at) VALUES (?,?,?,?,?,?)",
                (user_id, agent, action, target, json.dumps(detail or {}, default=str), _now()),
            )
            self._conn.commit()

    def agent_log(self, user_id: str, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM agent_log WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, limit)
            ).fetchall()
        return [dict(r) | {"detail": json.loads(r["detail"])} for r in rows]

    # -- profile ------------------------------------------------------------------
    def profile(self, user_id: str) -> dict:
        with self._lock:
            r = self._conn.execute("SELECT data FROM profiles WHERE user_id=?", (user_id,)).fetchone()
        return json.loads(r["data"]) if r else {}

    def update_profile(self, user_id: str, changes: dict, replace: bool = False) -> dict:
        """Merge changes into the profile (None values are ignored); replace=True drops keys not in `changes`."""
        data = ({} if replace else self.profile(user_id)) | {k: v for k, v in changes.items() if v is not None}
        with self._lock:
            self._conn.execute(
                "INSERT INTO profiles(user_id, data, updated_at) VALUES (?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at",
                (user_id, json.dumps(data), _now()),
            )
            self._conn.commit()
        return data

    # -- context (weather, cycle phase) per day -------------------------------------
    def set_context(self, user_id: str, date: str, data: dict) -> None:
        with self._lock:
            old = self._conn.execute(
                "SELECT data FROM context_days WHERE user_id=? AND date=?", (user_id, date)).fetchone()
            merged = (json.loads(old["data"]) if old else {}) | data
            self._conn.execute(
                "INSERT INTO context_days(user_id, date, data, created_at) VALUES (?,?,?,?) "
                "ON CONFLICT(user_id, date) DO UPDATE SET data=excluded.data",
                (user_id, date, json.dumps(merged), _now()),
            )
            self._conn.commit()

    def context(self, user_id: str) -> dict[str, dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT date, data FROM context_days WHERE user_id=? ORDER BY date", (user_id,)).fetchall()
        return {r["date"]: json.loads(r["data"]) for r in rows}

    def add_cycle_start(self, user_id: str, date: str) -> None:
        with self._lock:
            self._conn.execute("INSERT OR IGNORE INTO cycle_starts(user_id, date, created_at) VALUES (?,?,?)",
                               (user_id, date, _now()))
            self._conn.commit()

    def remove_cycle_start(self, user_id: str, date: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM cycle_starts WHERE user_id=? AND date=?", (user_id, date))
            self._conn.commit()
        return cur.rowcount > 0

    def cycle_starts(self, user_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT date FROM cycle_starts WHERE user_id=? ORDER BY date", (user_id,)).fetchall()
        return [r["date"] for r in rows]

    # -- research evidence ------------------------------------------------------------
    def add_evidence(self, user_id: str, topic: str, source: str, ext_id: str, data: dict, agent: str) -> int:
        with self._lock:
            self._conn.execute(
                "INSERT INTO evidence(user_id, topic, source, ext_id, data, created_by, created_at) "
                "VALUES (?,?,?,?,?,?,?) ON CONFLICT(user_id, source, ext_id) DO UPDATE SET "
                "data=excluded.data, topic=excluded.topic",
                (user_id, topic, source, ext_id, json.dumps(data), agent, _now()),
            )
            row = self._conn.execute(
                "SELECT id FROM evidence WHERE user_id=? AND source=? AND ext_id=?", (user_id, source, ext_id)
            ).fetchone()
            self._conn.commit()
        return int(row["id"])

    def evidence(self, user_id: str, topic: Optional[str] = None) -> list[dict]:
        q, args = "SELECT * FROM evidence WHERE user_id=?", [user_id]
        if topic:
            q += " AND topic=?"
            args.append(topic)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY id", args).fetchall()
        return [{k: r[k] for k in ("id", "topic", "source", "ext_id", "created_by", "created_at")}
                | json.loads(r["data"]) for r in rows]

    # -- hypotheses and interventions (same shape: keyed, status, JSON body) ------------
    def _upsert_keyed(self, table: str, user_id: str, key: str, cols: dict, data: dict, agent: str) -> dict:
        now = _now()
        names = list(cols)
        with self._lock:
            old = self._conn.execute(f"SELECT * FROM {table} WHERE user_id=? AND key=?", (user_id, key)).fetchone()
            if old:
                merged = json.loads(old["data"]) | data
                sets = ", ".join(f"{c}=?" for c in names)
                self._conn.execute(f"UPDATE {table} SET {sets}, data=?, updated_at=? WHERE id=?",
                                   [cols[c] for c in names] + [json.dumps(merged, default=str), now, old["id"]])
            else:
                self._conn.execute(
                    f"INSERT INTO {table}(user_id, key, {', '.join(names)}, data, created_by, created_at, updated_at) "
                    f"VALUES (?,?,{','.join('?' * len(names))},?,?,?,?)",
                    [user_id, key] + [cols[c] for c in names] + [json.dumps(data, default=str), agent, now, now])
            self._conn.commit()
            row = self._conn.execute(f"SELECT * FROM {table} WHERE user_id=? AND key=?", (user_id, key)).fetchone()
        return self._keyed(row)

    @staticmethod
    def _keyed(r: sqlite3.Row) -> dict:
        d = dict(r)
        return {k: v for k, v in d.items() if k != "data"} | json.loads(d["data"])

    def _list_keyed(self, table: str, user_id: str, order: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(f"SELECT * FROM {table} WHERE user_id=? ORDER BY {order}", (user_id,)).fetchall()
        return [self._keyed(r) for r in rows]

    def upsert_hypothesis(self, user_id: str, key: str, tier: int, status: str, data: dict, agent: str) -> dict:
        return self._upsert_keyed("hypotheses", user_id, key, {"tier": tier, "status": status}, data, agent)

    def hypotheses(self, user_id: str) -> list[dict]:
        return self._list_keyed("hypotheses", user_id, "tier, id")

    def set_hypothesis_status(self, user_id: str, hyp_id: int, status: str) -> Optional[dict]:
        with self._lock:
            cur = self._conn.execute("UPDATE hypotheses SET status=?, updated_at=? WHERE id=? AND user_id=?",
                                     (status, _now(), hyp_id, user_id))
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM hypotheses WHERE id=?", (hyp_id,)).fetchone()
        return self._keyed(row) if cur.rowcount else None

    def upsert_intervention(self, user_id: str, key: str, layer: int, status: str, data: dict, agent: str) -> dict:
        return self._upsert_keyed("interventions", user_id, key, {"layer": layer, "status": status}, data, agent)

    def interventions(self, user_id: str) -> list[dict]:
        return self._list_keyed("interventions", user_id, "layer, id")

    def set_intervention_status(self, user_id: str, iv_id: int, status: str, extra: Optional[dict] = None) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM interventions WHERE id=? AND user_id=?", (iv_id, user_id)).fetchone()
            if row is None:
                return None
            data = json.loads(row["data"]) | (extra or {})
            self._conn.execute("UPDATE interventions SET status=?, data=?, updated_at=? WHERE id=?",
                               (status, json.dumps(data, default=str), _now(), iv_id))
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM interventions WHERE id=?", (iv_id,)).fetchone()
        return self._keyed(row)

    # -- intake follow-up questions -----------------------------------------------------
    def add_question(self, user_id: str, date: str, field: str, question: str) -> Optional[int]:
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO intake_questions(user_id, date, field, question, created_at) VALUES (?,?,?,?,?)",
                (user_id, date, field, question, _now()))
            self._conn.commit()
        return int(cur.lastrowid) if cur.rowcount else None

    def questions(self, user_id: str, status: Optional[str] = "open") -> list[dict]:
        q, args = "SELECT * FROM intake_questions WHERE user_id=?", [user_id]
        if status:
            q += " AND status=?"
            args.append(status)
        with self._lock:
            rows = self._conn.execute(q + " ORDER BY date DESC, id", args).fetchall()
        return [dict(r) for r in rows]

    def close_question(self, user_id: str, qid: int, status: str, answer: Optional[str] = None) -> Optional[dict]:
        with self._lock:
            cur = self._conn.execute("UPDATE intake_questions SET status=?, answer=? WHERE id=? AND user_id=?",
                                     (status, answer, qid, user_id))
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM intake_questions WHERE id=?", (qid,)).fetchone()
        return dict(row) if cur.rowcount else None

    # -- accounts --------------------------------------------------------------------------
    def create_user(self, user_id: str, email: str, pw_hash: str) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO users(user_id, email, pw_hash, created_at) VALUES (?,?,?,?)",
                               (user_id, email, pw_hash, _now()))
            self._conn.commit()

    def user_by_email(self, email: str) -> Optional[dict]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        return dict(r) if r else None

    def user_by_id(self, user_id: str) -> Optional[dict]:
        with self._lock:
            r = self._conn.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()
        return dict(r) if r else None

    def add_session(self, token_hash: str, user_id: str, expires_at: str) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO sessions(token_hash, user_id, created_at, expires_at) VALUES (?,?,?,?)",
                               (token_hash, user_id, _now(), expires_at))
            self._conn.commit()

    def session_user(self, token_hash: str) -> Optional[str]:
        with self._lock:
            r = self._conn.execute("SELECT user_id, expires_at FROM sessions WHERE token_hash=?", (token_hash,)).fetchone()
        if r is None or r["expires_at"] < _now():
            return None
        return r["user_id"]

    def delete_session(self, token_hash: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))
            self._conn.commit()

    def delete_account(self, user_id: str) -> None:
        """Hard delete: the account, its sessions and every row of its data."""
        self.clear_user(user_id)
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
            self._conn.execute("DELETE FROM users WHERE user_id=?", (user_id,))
            self._conn.commit()

    def export_user(self, user_id: str) -> dict:
        """Everything stored about one user, as plain JSON (data portability)."""
        return {
            "exported_at": _now(),
            "profile": self.profile(user_id),
            "entries": [e.model_dump(mode="json") for e in self.get_entries(user_id)],
            "facts": [f.model_dump() for f in self.facts(user_id, include_inactive=True)],
            "memory_events": self.events(user_id),
            "flags": self.flags(user_id),
            "cycle_starts": self.cycle_starts(user_id),
            "context_days": self.context(user_id),
            "evidence": self.evidence(user_id),
            "hypotheses": self.hypotheses(user_id),
            "interventions": self.interventions(user_id),
            "intake_questions": self.questions(user_id, status=None),
            "agent_log": self.agent_log(user_id, limit=100000),
        }
