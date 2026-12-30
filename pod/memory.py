"""Local SQLite project memory for the disconnected U1 design pod."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

def project_root():
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()


ROOT = project_root()
DEFAULT_DB = ROOT / "data" / "u1-memory.sqlite"
KINDS = (
    "requirement",
    "dimension",
    "assumption",
    "path",
    "tool",
    "file",
    "rejection",
    "question",
    "decision",
    "note",
    "markup",
)
SECRET_RE = re.compile(
    r"(api[_-]?key|authorization|bearer\s+[a-z0-9._\-]+|sk-[a-z0-9]{8,}|password\s*[:=]|secret\s*[:=])",
    re.I,
)
DIMENSION_RE = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z0-9 _/-]{0,40}?)?\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mm|millimet(?:er|re)s?|cm|in|inch|inches)\b",
    re.I,
)
FILE_RE = re.compile(r"\b((?:inputs|outputs)/[A-Za-z0-9._\-/]+)")
PATH_RE = re.compile(r"\b(code-3d|text-image-3d)\b", re.I)
QUESTION_RE = re.compile(r"([^?\n]{8,180}\?)")
_LOCK = threading.Lock()


def utcnow():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def db_path():
    override = os.environ.get("U1_MEMORY_DB", "").strip()
    return Path(override).resolve() if override else DEFAULT_DB


def contains_secret(text):
    return bool(SECRET_RE.search(str(text or "")))


def safe_text(text, limit=1200):
    value = " ".join(str(text or "").split())
    if not value or contains_secret(value):
        return ""
    return value[:limit]


def project_file(path):
    raw_text = str(path or "").strip().replace("\\", "/")
    if not raw_text:
        return None
    rel = ""
    if raw_text.startswith("outputs/") or raw_text.startswith("inputs/"):
        rel = raw_text
    else:
        for prefix in ("outputs/", "inputs/"):
            marker = "/" + prefix
            if marker in raw_text:
                rel = prefix + raw_text.split(marker, 1)[1]
                break
    if rel:
        parts = Path(rel).parts
        if ".." in parts or not parts or parts[0] not in {"inputs", "outputs"}:
            return None
        return str(Path(*parts))
    raw = Path(raw_text)
    root = project_root()
    target = raw if raw.is_absolute() else (root / raw)
    try:
        resolved = target.resolve()
        found = resolved.relative_to(root)
    except (OSError, ValueError):
        return None
    if not found.parts or found.parts[0] not in {"inputs", "outputs"}:
        return None
    return str(found)


class MemoryStore:
    def __init__(self, path=None):
        self.path = Path(path) if path else db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _init(self):
        with _LOCK, self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    exact INTEGER NOT NULL DEFAULT 1,
                    forgotten INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(job_id) REFERENCES jobs(id)
                );
                CREATE INDEX IF NOT EXISTS memories_job_kind ON memories(job_id, kind, forgotten);
                """
            )

    def create_job(self, title="", job_id=None):
        now = utcnow()
        key = job_id or uuid4().hex
        title = safe_text(title, 200)
        with _LOCK, self.connect() as conn:
            existing = conn.execute("SELECT id FROM jobs WHERE id = ?", (key,)).fetchone()
            if existing:
                conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (now, key))
            else:
                conn.execute(
                    "INSERT INTO jobs(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (key, title, now, now),
                )
        return key

    def get_job(self, job_id):
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def list_jobs(self, limit=50):
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM jobs ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def rename_job(self, job_id, title):
        if not self.get_job(job_id):
            raise ValueError("Unknown project")
        clean = safe_text(title, 200)
        if not clean:
            raise ValueError("Project name is required")
        with _LOCK, self.connect() as conn:
            conn.execute(
                "UPDATE jobs SET title = ?, updated_at = ? WHERE id = ?",
                (clean, utcnow(), job_id),
            )
        return self.get_job(job_id)

    def touch(self, job_id):
        with _LOCK, self.connect() as conn:
            conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (utcnow(), job_id))

    def write(self, job_id, kind, key, value, exact=True):
        if kind not in KINDS:
            raise ValueError("Unknown memory kind")
        if not self.get_job(job_id):
            raise ValueError("Unknown job")
        clean_key = safe_text(key, 120) or kind
        clean_value = safe_text(value)
        if not clean_value:
            return None
        if kind == "file":
            allowed = project_file(clean_value)
            if not allowed:
                return None
            clean_value = allowed
        now = utcnow()
        with _LOCK, self.connect() as conn:
            conn.execute(
                """
                UPDATE memories SET forgotten = 1
                WHERE job_id = ? AND kind = ? AND key = ? AND forgotten = 0
                """,
                (job_id, kind, clean_key),
            )
            cur = conn.execute(
                """
                INSERT INTO memories(job_id, kind, key, value, exact, forgotten, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                """,
                (job_id, kind, clean_key, clean_value, 1 if exact else 0, now),
            )
            conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (now, job_id))
            return cur.lastrowid

    def read(self, job_id, kind=None, include_forgotten=False):
        sql = "SELECT * FROM memories WHERE job_id = ?"
        args = [job_id]
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        if not include_forgotten:
            sql += " AND forgotten = 0"
        sql += " ORDER BY id ASC"
        with self.connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        return [dict(row) for row in rows]

    def search(self, job_id, query, limit=20):
        needle = f"%{safe_text(query, 80)}%"
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM memories
                WHERE job_id = ? AND forgotten = 0 AND (key LIKE ? OR value LIKE ? OR kind LIKE ?)
                ORDER BY exact DESC, id DESC
                LIMIT ?
                """,
                (job_id, needle, needle, needle, int(limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def forget(self, job_id, key=None, memory_id=None):
        if memory_id is None and not key:
            raise ValueError("Forget needs a key or memory id")
        with _LOCK, self.connect() as conn:
            if memory_id is not None:
                cur = conn.execute(
                    "UPDATE memories SET forgotten = 1 WHERE job_id = ? AND id = ?",
                    (job_id, int(memory_id)),
                )
            else:
                cur = conn.execute(
                    "UPDATE memories SET forgotten = 1 WHERE job_id = ? AND key = ? AND forgotten = 0",
                    (job_id, safe_text(key, 120)),
                )
            conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (utcnow(), job_id))
            return cur.rowcount

    def summary(self, job_id, query="", limit=24):
        rows = self.search(job_id, query, limit=limit) if query else self.read(job_id)
        if query:
            exact = [row for row in self.read(job_id) if row["kind"] in {"dimension", "file", "path", "question"}]
            seen = {row["id"] for row in rows}
            for row in exact:
                if row["id"] not in seen:
                    rows.append(row)
        rows = rows[:limit]
        grouped = {kind: [] for kind in KINDS}
        for row in rows:
            grouped[row["kind"]].append(row)
        lines = [f"Job {job_id}"]
        labels = (
            ("dimension", "Dimensions"),
            ("requirement", "Requirements"),
            ("assumption", "Accepted assumptions"),
            ("path", "Modeling path"),
            ("decision", "Decisions"),
            ("file", "Files"),
            ("tool", "Recent tool results"),
            ("rejection", "Rejected options"),
            ("question", "Open questions"),
            ("note", "Notes"),
        )
        for kind, title in labels:
            items = grouped[kind][-8:]
            if not items:
                continue
            lines.append(f"{title}:")
            for item in items:
                mark = "" if item["exact"] else " (summary)"
                lines.append(f"- {item['key']}: {item['value']}{mark}")
        if len(lines) == 1:
            lines.append("No stored facts yet.")
        return "\n".join(lines)


def extract_facts(text, source="user"):
    facts = []
    clean = safe_text(text, 4000)
    if not clean:
        return facts
    for match in DIMENSION_RE.finditer(clean):
        label = (match.group("label") or "dimension").strip(" :-")
        unit = match.group("unit").lower()
        if unit.startswith("millimet"):
            unit = "mm"
        if unit in {"in", "inch", "inches"}:
            unit = "in"
        facts.append({
            "kind": "dimension",
            "key": label[:80] or "dimension",
            "value": f"{match.group('value')} {unit}",
            "exact": True,
        })
    for match in FILE_RE.finditer(clean):
        path = project_file(match.group(1))
        if path:
            facts.append({"kind": "file", "key": path, "value": path, "exact": True})
    for match in PATH_RE.finditer(clean):
        facts.append({"kind": "path", "key": "modeling_path", "value": match.group(1).lower(), "exact": True})
    if source == "user":
        facts.append({"kind": "requirement", "key": "latest_request", "value": clean[:500], "exact": True})
        for match in QUESTION_RE.finditer(clean):
            facts.append({"kind": "question", "key": "user_question", "value": match.group(1).strip(), "exact": True})
    if source == "assistant":
        lower = clean.lower()
        if "assum" in lower:
            facts.append({"kind": "assumption", "key": "stated_assumption", "value": clean[:400], "exact": False})
        if "reject" in lower or "will not" in lower or "cannot" in lower:
            facts.append({"kind": "rejection", "key": "rejected_option", "value": clean[:400], "exact": False})
        for match in QUESTION_RE.finditer(clean):
            facts.append({"kind": "question", "key": "open_question", "value": match.group(1).strip(), "exact": True})
        if "code-3d" in lower or "text-image-3d" in lower:
            path = "text-image-3d" if "text-image-3d" in lower else "code-3d"
            facts.append({"kind": "path", "key": "modeling_path", "value": path, "exact": True})
    return facts


def record_facts(store, job_id, facts):
    written = []
    for fact in facts:
        memory_id = store.write(
            job_id,
            fact["kind"],
            fact["key"],
            fact["value"],
            exact=fact.get("exact", True),
        )
        if memory_id:
            written.append(memory_id)
    return written


def record_tool(store, job_id, tool, arguments, result):
    payload = {
        "tool": tool,
        "arguments": arguments or {},
        "result": result,
    }
    text = json.dumps(payload, default=str)
    store.write(job_id, "tool", tool, text[:800], exact=True)
    if isinstance(result, dict):
        if result.get("error"):
            store.write(job_id, "rejection", tool, str(result["error"])[:400], exact=True)
        for key in ("path", "stl", "step", "blend", "fcstd", "out"):
            if result.get(key):
                store.write(job_id, "file", str(result[key]), str(result[key]), exact=True)
        for key in ("parts", "outputs", "files"):
            for item in result.get(key) or []:
                store.write(job_id, "file", str(item), str(item), exact=True)
        dims = result.get("dimensions_mm")
        if dims:
            store.write(job_id, "dimension", result.get("path") or tool, f"{dims} mm", exact=True)
    return True


def open_store():
    return MemoryStore()
