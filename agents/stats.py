"""Durable folder-pinned task and per-model usage statistics.

Independent of expiring session files; one transaction per usage event supports
concurrent agents without read/modify/write races.
"""
import logging
from contextlib import contextmanager
import sqlite3
import time
import threading
import uuid
from pathlib import Path

_LOG = logging.getLogger(__name__)


def database_path():
    return Path.home() / ".agents" / "stats.db"


@contextmanager
def _connect(read_only=False):
    path = database_path()
    if not read_only:
        path.parent.mkdir(parents=True, exist_ok=True)
    db = (sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
          if read_only else sqlite3.connect(path, timeout=30))
    db.row_factory = sqlite3.Row
    if not read_only:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY, folder_hash TEXT NOT NULL,
            folder_path TEXT NOT NULL, session_id TEXT NOT NULL,
            started REAL NOT NULL, updated REAL NOT NULL,
            status TEXT NOT NULL, interruptions INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS tasks_folder ON tasks(folder_hash);
        CREATE TABLE IF NOT EXISTS runtime (
            task_id TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
            cost REAL NOT NULL DEFAULT 0, seconds REAL NOT NULL DEFAULT 0,
            PRIMARY KEY(task_id, provider, model)
        );
        CREATE TABLE IF NOT EXISTS usage (
            task_id TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
            cost REAL NOT NULL DEFAULT 0, calls INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(task_id, provider, model)
        );
    """)
    try:
        with db:
            db.execute("BEGIN" if read_only else "BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()


class TaskTracker:
    """Persist usage and monotonic active-time checkpoints across resumes.

    Never extrapolate from wall timestamps: a dead process must not keep adding
    runtime. Historical usage stays separate from timed cost so upgrading cannot
    divide old charges by only a new run's duration.
    """

    def __init__(self, session_id, task_id=None, resume=False):
        from .memory import folder_hash, folder_path
        self.folder_hash = folder_hash()
        self.folder_path = folder_path()
        self.task_id = task_id or uuid.uuid4().hex
        self._lock = threading.RLock()
        self._active_since = time.monotonic()
        self._last_model = None
        now = time.time()
        with _connect() as db:
            if resume and task_id is None:
                prior = db.execute(
                    "SELECT id FROM tasks WHERE folder_hash=? AND session_id=? "
                    "ORDER BY started DESC LIMIT 1",
                    (self.folder_hash, session_id)).fetchone()
                if prior:
                    self.task_id = prior["id"]
            # Do not permit a restored ID to attach usage to another folder.
            row = db.execute("SELECT folder_hash FROM tasks WHERE id=?",
                             (self.task_id,)).fetchone()
            if row and row["folder_hash"] != self.folder_hash:
                self.task_id = uuid.uuid4().hex
            db.execute("""
                INSERT INTO tasks VALUES (?, ?, ?, ?, ?, ?, 'unfinished', 0)
                ON CONFLICT(id) DO UPDATE SET
                    folder_path=excluded.folder_path, updated=excluded.updated,
                    status='unfinished'
            """, (self.task_id, self.folder_hash, self.folder_path,
                  session_id, now, now))

    def _checkpoint(self, db, now, model=None, cost=0):
        key = model or self._last_model
        if key is not None:
            seconds = (max(0, now - self._active_since)
                       if self._active_since is not None else 0)
            db.execute(
                """INSERT INTO runtime VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(task_id, provider, model) DO UPDATE SET
                    cost=cost+excluded.cost, seconds=seconds+excluded.seconds""",
                (self.task_id, *key, cost, seconds))

    def record_usage(self, usage):
        with self._lock:
            self._record_usage(usage)

    def _record_usage(self, usage):
        key = (_provider_name(usage["provider"]), usage["model"])
        with _connect() as db:
            now = time.monotonic()
            self._checkpoint(db, now, key, usage["cost"])
            db.execute("""
                INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id, provider, model) DO UPDATE SET
                    cost=cost+excluded.cost, calls=calls+excluded.calls,
                    input_tokens=input_tokens+excluded.input_tokens,
                    cache_read_tokens=cache_read_tokens+excluded.cache_read_tokens,
                    output_tokens=output_tokens+excluded.output_tokens,
                    reasoning_tokens=reasoning_tokens+excluded.reasoning_tokens
            """, (self.task_id, _provider_name(usage["provider"]), usage["model"], usage["cost"],
                  usage.get("calls", 1),
                  usage["input_tokens"], usage["cache_read_tokens"],
                  usage["output_tokens"], usage["reasoning_tokens"]))
        # Advance only after the transaction commits.
        if self._active_since is not None:
            self._active_since = now
        self._last_model = key

    def resume(self):
        with self._lock:
            if self._active_since is None:
                self._active_since = time.monotonic()

    def _stop(self, status, interruption=False):
        with _connect() as db:
            self._checkpoint(db, time.monotonic())
            db.execute(
                """UPDATE tasks SET interruptions=interruptions+?,
                   updated=?, status=? WHERE id=?""",
                (int(interruption), time.time(), status, self.task_id))
        self._active_since = None

    def interrupt(self):
        with self._lock:
            self._stop("interrupted", interruption=True)

    def finish(self, status):
        if status not in {"successful", "failed", "interrupted", "unfinished"}:
            raise ValueError("Invalid task status")
        with self._lock:
            self._stop(status)
            if status == "unfinished":
                self.resume()


def read_stats(global_scope=False):
    """Aggregate without creating a database or folder identity for empty reports."""
    from .memory import _read_folder_hash, folder_path
    path = None if global_scope else folder_path()
    if not database_path().exists():
        return {"folder": path, "tasks": {}, "interruptions": 0, "models": []}
    identity = None
    if not global_scope:
        identity = _read_folder_hash(Path(path) / ".agent")
        if identity is None:
            # Match memory's legacy identity when persistence was unavailable.
            import hashlib
            identity = hashlib.sha256(path.encode()).hexdigest()
    where = "" if global_scope else " WHERE t.folder_hash=?"
    args = () if global_scope else (identity,)
    with _connect(read_only=True) as db:
        # Older databases store backend class names. Canonicalize before
        # grouping both tables, without mutating historical rows.
        db.create_function("provider_name", 1, _provider_name, deterministic=True)
        tasks = dict(db.execute(
            "SELECT status, COUNT(*) FROM tasks t" + where + " GROUP BY status",
            args).fetchall())
        interruptions = db.execute(
            "SELECT COALESCE(SUM(interruptions),0) FROM tasks t" + where,
            args).fetchone()[0]
        models = [dict(row) for row in db.execute("""
            SELECT provider_name(u.provider) provider, u.model, SUM(u.cost) cost, SUM(u.calls) calls,
                   SUM(u.input_tokens) input_tokens,
                   SUM(u.cache_read_tokens) cache_read_tokens,
                   SUM(u.output_tokens) output_tokens,
                   SUM(u.reasoning_tokens) reasoning_tokens
            FROM usage u JOIN tasks t ON u.task_id=t.id
        """ + where + " GROUP BY provider_name(u.provider), u.model ORDER BY cost DESC, u.model, provider",
            args)]
        timed = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='runtime'").fetchone():
            timed = {(row["provider"], row["model"]): row for row in db.execute(
                """SELECT provider_name(r.provider) provider, r.model, SUM(r.cost) timed_cost,
                          SUM(r.seconds) active_seconds
                   FROM runtime r JOIN tasks t ON r.task_id=t.id"""
                + where + " GROUP BY provider_name(r.provider), r.model", args)}
        for row in models:
            timing = timed.get((row["provider"], row["model"]))
            row["active_seconds"] = timing["active_seconds"] if timing else 0
            row["timed_cost"] = timing["timed_cost"] if timing else 0
    return {"folder": path, "tasks": tasks, "interruptions": interruptions,
            "models": models}


def safely(tracker, method, *args):
    """Statistics failures must never stop useful work."""
    if tracker is not None:
        try:
            return getattr(tracker, method)(*args)
        except Exception:
            _LOG.warning("Could not update agent statistics", exc_info=True)


def _provider_name(name):
    return {
        "OpenAIBackend": "openai", "AnthropicBackend": "anthropic",
        "GeminiBackend": "gemini", "DeepSeekBackend": "deepseek",
        "MinimaxBackend": "minimax", "KimiBackend": "kimi",
        "CerebrasBackend": "cerebras", "LocalBackend": "local",
        "OpenAICompatBackend": "openai-compatible",
    }.get(name, name)
