"""Opt-in local semantic memory. No connection to the inference gateway."""
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3

SESSION = re.compile(r"[a-zA-Z0-9_-]{1,64}\Z")
REF = re.compile(r"[0-9a-f]{64}\Z")
FIELDS = {"summary", "facts", "completed", "pending", "next_action"}
MAX_EVIDENCE_BYTES = 2 * 1024 * 1024
MAX_STATE_BYTES = 32 * 1024


def validate_state(state):
    if not isinstance(state, dict) or set(state) != FIELDS:
        raise ValueError("invalid checkpoint schema")
    for key in ("summary", "next_action"):
        if not isinstance(state[key], str):
            raise ValueError("invalid checkpoint text")
    for key in ("completed", "pending"):
        if not isinstance(state[key], list) or not all(isinstance(s, str) for s in state[key]):
            raise ValueError("invalid checkpoint list")
    if not isinstance(state["facts"], list):
        raise ValueError("invalid facts")
    for fact in state["facts"]:
        if (not isinstance(fact, dict) or set(fact) != {"claim", "evidence"}
                or not isinstance(fact["claim"], str) or not isinstance(fact["evidence"], str)
                or not REF.fullmatch(fact["evidence"])):
            raise ValueError("invalid evidence reference")
    encoded = json.dumps(state, ensure_ascii=False, allow_nan=False, sort_keys=True)
    if len(encoded.encode("utf-8")) > MAX_STATE_BYTES:
        raise ValueError("checkpoint too large")
    return encoded


class Store:
    """One trusted local operator, private new directory, per-session quotas.

    Raw evidence IS persisted. No encryption or multi-tenant isolation is
    claimed. Never expose this database via the inference HTTP service.
    """
    def __init__(self, directory, *, create=False, quota=64*1024*1024, max_versions=256):
        if type(quota) is not int or quota <= 0 or type(max_versions) is not int or max_versions < 1:
            raise ValueError("invalid quota")
        self.directory = Path(directory).absolute()
        if create:
            self.directory.mkdir(mode=0o700, exist_ok=False)
        if self.directory.resolve() != self.directory:
            raise ValueError("symlink or traversal in store path")
        info = self.directory.stat()
        if not self.directory.is_dir() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("store directory must be private and owned by current user")
        path = self.directory / "context.sqlite3"
        if create:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
        info = path.lstat()
        if path.is_symlink() or not path.is_file() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("unsafe database path")
        self.db = sqlite3.connect(path, isolation_level=None, timeout=5)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.quota, self.max_versions = quota, max_versions
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions(
                id TEXT PRIMARY KEY, objective TEXT NOT NULL, constraints_json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS evidence(
                session TEXT REFERENCES sessions(id), ref TEXT, body BLOB NOT NULL,
                PRIMARY KEY(session, ref));
            CREATE TABLE IF NOT EXISTS checkpoints(
                session TEXT REFERENCES sessions(id), version INTEGER, state_json TEXT NOT NULL,
                PRIMARY KEY(session, version));
        """)

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def new_session(self, session, objective, constraints):
        if not isinstance(session, str) or not SESSION.fullmatch(session):
            raise ValueError("invalid session ID")
        if not isinstance(objective, str) or not objective or not isinstance(constraints, list) or not all(
                isinstance(s, str) for s in constraints):
            raise ValueError("invalid task")
        encoded = json.dumps(constraints, ensure_ascii=False)
        if len(objective.encode()) + len(encoded.encode()) > MAX_STATE_BYTES:
            raise ValueError("task too large")
        self.db.execute("INSERT INTO sessions VALUES(?,?,?)", (session, objective, encoded))

    def task(self, session):
        row = self.db.execute("SELECT objective,constraints_json FROM sessions WHERE id=?", (session,)).fetchone()
        if row is None:
            raise KeyError("unknown session")
        return {"objective": row[0], "constraints": json.loads(row[1])}

    def _archive_locked(self, session, text):
        """Caller owns the write transaction; evidence and ledger commit together."""
        self.task(session)
        if not isinstance(text, str):
            raise ValueError("text evidence only")
        data = text.encode("utf-8")
        if not data or len(data) > MAX_EVIDENCE_BYTES:
            raise ValueError("invalid evidence size")
        ref = hashlib.sha256(data).hexdigest()
        if not self.db.execute("SELECT 1 FROM evidence WHERE session=? AND ref=?", (session, ref)).fetchone():
            total = self.db.execute("SELECT COALESCE(SUM(length(body)),0) FROM evidence WHERE session=?", (session,)).fetchone()[0]
            if total + len(data) > self.quota:
                raise ValueError("evidence quota exceeded")
            self.db.execute("INSERT INTO evidence VALUES(?,?,?)", (session, ref, data))
        return ref

    def archive(self, session, text):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            ref = self._archive_locked(session, text)
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return ref

    def refs(self, session):
        self.task(session)
        return [r[0] for r in self.db.execute("SELECT ref FROM evidence WHERE session=? ORDER BY rowid", (session,))]

    def read(self, session, ref, *, offset=0, limit=4096):
        if not isinstance(ref, str) or not REF.fullmatch(ref):
            raise ValueError("invalid ref")
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 16384:
            raise ValueError("invalid retrieval bounds")
        text = self._read_text(session, ref)
        return {"ref": ref, "offset_chars": offset, "text": text[offset:offset+limit],
                "total_chars": len(text)}

    def _read_text(self, session, ref):
        row = self.db.execute("SELECT body FROM evidence WHERE session=? AND ref=?", (session, ref)).fetchone()
        if row is None:
            raise KeyError("unknown evidence")
        if hashlib.sha256(row[0]).hexdigest() != ref:
            raise ValueError("evidence integrity failed")
        return row[0].decode("utf-8")

    def latest(self, session):
        self.task(session)
        row = self.db.execute("SELECT version,state_json FROM checkpoints WHERE session=? ORDER BY version DESC LIMIT 1", (session,)).fetchone()
        return (row[0], json.loads(row[1])) if row else (0, None)

    def checkpoint(self, session, expected_version, state):
        encoded = validate_state(state)
        if type(expected_version) is not int or expected_version < 0:
            raise ValueError("invalid expected version")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            version, _ = self.latest(session)
            if version != expected_version:
                raise ValueError("stale checkpoint")
            if version >= self.max_versions:
                raise ValueError("checkpoint quota exceeded")
            for fact in state["facts"]:
                if not self.db.execute("SELECT 1 FROM evidence WHERE session=? AND ref=?", (session, fact["evidence"])).fetchone():
                    raise ValueError("unknown checkpoint evidence")
            self.db.execute("INSERT INTO checkpoints VALUES(?,?,?)", (session, version+1, encoded))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return version+1
