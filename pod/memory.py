"""Local SQLite project memory for the disconnected U1 design pod.

Each design project is a row in the jobs table of data/u1-memory.sqlite
(override with U1_MEMORY_DB). Facts about that job live in memories:
dimensions, files, decisions, tool results and so on. artifacts.py,
graph.py, agent.py, markup.py and app.py all call open_store() so later
turns can reuse the same project's constraints without a raw chat log.

Writes replace the previous live row for the same (job, kind, key) by
marking the old row forgotten. Secrets and paths outside inputs/outputs
are dropped rather than stored. extract_facts() pulls dimensions, file
paths and modeling-path names out of user and assistant text.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

# ---------------------------------------------------------------------------
# Paths, kinds and extraction patterns
# ---------------------------------------------------------------------------

def project_root():
    """Return the resolved studio root, honoring U1_ROOT for tests."""
    # U1_ROOT lets tests point memory at a temporary studio root.
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()


ROOT = project_root()
# Default database lives under data/. U1_MEMORY_DB overrides the path.
DEFAULT_DB = ROOT / "data" / "u1-memory.sqlite"
# Allowed memories.kind values. write() rejects anything else.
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
# Drop any stored text that looks like a credential. Matching is case-insensitive.
SECRET_RE = re.compile(
    r"(api[_-]?key|authorization|bearer\s+[a-z0-9._\-]+|sk-[a-z0-9]{8,}|password\s*[:=]|secret\s*[:=])",
    re.I,
)
# Capture an optional label plus a number and a length unit (mm/cm/in and spellings).
DIMENSION_RE = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z0-9 _/-]{0,40}?)?\s*(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>mm|millimet(?:er|re)s?|cm|in|inch|inches)\b",
    re.I,
)
# Relative project files mentioned in chat, e.g. outputs/owl/part.stl
FILE_RE = re.compile(r"\b((?:inputs|outputs)/[A-Za-z0-9._\-/]+)")
PATH_RE = re.compile(r"\b(code-3d|text-image-3d)\b", re.I)
QUESTION_RE = re.compile(r"([^?\n]{8,180}\?)")
# Serializes schema init and mutating writes across threads in this process.
_LOCK = threading.Lock()


def utcnow():
    """UTC timestamp with second precision, used for created_at/updated_at."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def db_path():
    """Return the SQLite path. U1_MEMORY_DB overrides the default data file."""
    # A non-empty U1_MEMORY_DB is resolved to an absolute path.
    override = os.environ.get("U1_MEMORY_DB", "").strip()
    return Path(override).resolve() if override else DEFAULT_DB


# ---------------------------------------------------------------------------
# Text and path sanitizers (also imported by artifacts.py and markup.py)
# ---------------------------------------------------------------------------

def contains_secret(text):
    """True when text matches SECRET_RE and must not be stored or echoed."""
    return bool(SECRET_RE.search(str(text or "")))


def safe_text(text, limit=1200):
    """Collapse whitespace, reject secrets, and truncate.

    Returns "" for empty input or anything that looks like a credential so
    callers can skip the write. Default limit is 1200 characters.
    """
    # safe_text collapses whitespace, rejects secrets, and truncates to limit
    # (default 1200). Empty or secret input returns "" so callers can skip the write.
    value = " ".join(str(text or "").split())
    if not value or contains_secret(value):
        return ""
    return value[:limit]


def project_file(path):
    """Normalize a path to a relative inputs/ or outputs/ location, or None.

    Accepts already-relative paths, host or container absolute paths that
    contain /inputs/ or /outputs/, and paths relative to the studio root.
    Rejects ".." and anything whose first component is not inputs or outputs.
    Used when recording files in memory and when artifacts.py stores drafts.
    """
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


# ---------------------------------------------------------------------------
# SQLite store: jobs and memories
# ---------------------------------------------------------------------------

class MemoryStore:
    """SQLite-backed job list and per-job fact table.

    Each method opens its own connection. WAL mode lets readers proceed
    while a writer holds _LOCK. Rows use sqlite3.Row so callers get dicts.
    """

    def __init__(self, path=None):
        """Open or create the database at path (default db_path()) and init schema."""
        self.path = Path(path) if path else db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def connect(self):
        """Return a new connection with Row factory, foreign keys and WAL."""
        # Each method opens its own connection. timeout 30 waits on a locked database.
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _init(self):
        """Create jobs, memories and the lookup index if they do not exist.

        jobs.id is the project uuid (or a caller-supplied id). memories rows
        belong to one job; forgotten=1 hides a replaced or deleted fact
        without deleting history. exact=0 marks a summarized assumption.
        """
        # _init creates jobs, memories, and the lookup index if they do not exist.
        # forgotten=1 hides a replaced fact without deleting history. exact=0 marks
        # a summarized assumption.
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
        """Insert a job or bump updated_at if job_id already exists.

        If job_id is omitted a uuid4 hex id is generated. Title is sanitized
        to 200 characters. Returns the job id. Existing titles are not
        overwritten here; rename_job does that.
        """
        # create_job inserts a job or bumps updated_at if job_id already exists.
        # Omitted job_id becomes uuid4 hex. Title is sanitized to 200 characters.
        # Existing titles are not overwritten here.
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
        """Return the jobs row as a dict, or None if the id is unknown."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def list_jobs(self, limit=50):
        """Return recent jobs newest-first as dicts with id, title and timestamps."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM jobs ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def rename_job(self, job_id, title):
        """Change a job title. Raises ValueError if the job is missing or the name is empty."""
        # rename_job raises if the job is missing or the sanitized name is empty.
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
        """Bump updated_at so list_jobs surfaces this project. No-op if the id is unknown."""
        with _LOCK, self.connect() as conn:
            conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (utcnow(), job_id))

    def write(self, job_id, kind, key, value, exact=True):
        """Store one fact, replacing any live row with the same kind and key.

        Returns the new memory id, or None if the value is empty, secret, or
        (for kind "file") not a project path. Raises ValueError for an unknown
        kind or job. Side effect: marks previous matching rows forgotten and
        updates the job timestamp.
        """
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
            # One live value per (job, kind, key); older rows stay as forgotten history.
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
        """Return memory rows for a job, oldest first.

        kind filters to one KINDS value. Forgotten rows are omitted unless
        include_forgotten is True.
        """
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
        """LIKE-search live rows by key, value or kind.

        Exact facts sort before summaries, then newest first. query is
        sanitized and truncated to 80 characters before wrapping in %.
        """
        # search sanitizes and truncates the query to 80 characters before LIKE.
        # Exact facts sort before summaries, then newest first. limit defaults to 20.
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
        """Mark matching live rows forgotten. Needs a key or a memory id.

        Forgetting by id updates that one row even if already forgotten.
        Forgetting by key only touches currently live rows. Returns the
        SQLite rowcount. Raises ValueError if neither key nor id is given.
        """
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
        """Build a grouped text summary for the agent context packet.

        With a query, search hits are merged with every live dimension, file,
        path and question so sizes are not dropped just because they missed
        the LIKE match. Each kind shows at most its last 8 rows. exact=0
        rows are labeled "(summary)". markup kind is stored but not listed
        in the labels tuple, so markup rows are grouped but never printed.
        """
        rows = self.search(job_id, query, limit=limit) if query else self.read(job_id)
        if query:
            exact = [row for row in self.read(job_id) if row["kind"] in {"dimension", "file", "path", "question"}]
            seen = {row["id"] for row in rows}
            for row in exact:
                if row["id"] not in seen:
                    rows.append(row)
        # Default limit is 24. Each kind later shows at most its last 8 rows.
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


# ---------------------------------------------------------------------------
# Fact extraction from chat text and tool results
# ---------------------------------------------------------------------------

def extract_facts(text, source="user"):
    """Pull structured facts out of a chat turn.

    Always looks for dimensions, inputs/outputs paths, and code-3d /
    text-image-3d mentions. User text also stores the latest request and
    any questions. Assistant text stores assumptions and rejections as
    inexact summaries, plus open questions. Returns a list of dicts with
    kind, key, value, exact. Empty or secret text yields [].
    """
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
    """Write each extracted fact. Returns the list of new memory ids that succeeded."""
    written = []
    for fact in facts:
        # exact defaults to True when the fact dict omitted it.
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
    """Persist one MCP tool call and any files, errors or dimensions in the result.

    The tool row stores a truncated JSON payload. result["error"] becomes a
    rejection. Common path keys and list keys (parts, outputs, files) become
    file facts. dimensions_mm becomes a dimension fact keyed by path or tool
    name. Always returns True.
    """
    # record_tool stores a truncated JSON payload of the tool call.
    # result error becomes a rejection. Common path keys and list keys become
    # file facts. dimensions_mm becomes a dimension fact.
    payload = {
        "tool": tool,
        "arguments": arguments or {},
        "result": result,
    }
    # default=str keeps Path and other non-JSON values from raising.
    text = json.dumps(payload, default=str)
    # The tool row value is capped at 800 characters.
    store.write(job_id, "tool", tool, text[:800], exact=True)
    # Non-dict results only produce the tool row.
    if isinstance(result, dict):
        # Error text is stored as a rejection keyed by the tool name.
        if result.get("error"):
            store.write(job_id, "rejection", tool, str(result["error"])[:400], exact=True)
        for key in ("path", "stl", "step", "blend", "fcstd", "out"):
            if result.get(key):
                store.write(job_id, "file", str(result[key]), str(result[key]), exact=True)
        for key in ("parts", "outputs", "files"):
            for item in result.get(key) or []:
                store.write(job_id, "file", str(item), str(item), exact=True)
        # dimensions_mm is stored as a dimension fact keyed by path or tool name.
        dims = result.get("dimensions_mm")
        if dims:
            store.write(job_id, "dimension", result.get("path") or tool, f"{dims} mm", exact=True)
    # record_tool always returns True after attempting the writes.
    return True


def open_store():
    """Construct a MemoryStore on the process default database path."""
    # open_store constructs a MemoryStore on the process default database path.
    return MemoryStore()
