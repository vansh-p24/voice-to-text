"""Self-service user accounts, scrypt password hashing, sessions, and FastAPI portal helpers."""
from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

EMAIL_MIN_LEN = 5
PASSWORD_MIN_LEN = 8
SESSION_TTL_DAYS = 14
SESSION_COOKIE_NAME = "stt_session"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def normalize_email(email: str) -> str:
    cleaned = email.strip().lower()
    if (
        len(cleaned) < EMAIL_MIN_LEN
        or " " in cleaned
        or cleaned.count("@") != 1
    ):
        raise ValueError("Enter a valid email address")
    local, domain = cleaned.split("@", 1)
    if not local or "." not in domain or domain.startswith(".") or domain.endswith("."):
        raise ValueError("Enter a valid email address")
    return cleaned


def hash_password(password: str) -> str:
    if len(password) < PASSWORD_MIN_LEN:
        raise ValueError(f"Password must be at least {PASSWORD_MIN_LEN} characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, salt_hex, digest_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False
    actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return secrets.compare_digest(actual, expected)


def hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class UserRecord:
    id: int
    email: str
    created_at: str

    def to_dict(self) -> dict:
        return {"id": self.id, "email": self.email, "created_at": self.created_at}


class UserStore:
    """SQLite store for self-service user accounts and hashed session tokens."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._write_lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        return conn

    def _init_db(self) -> None:
        with self._write_lock:
            with closing(self._connect()) as conn:
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        email TEXT NOT NULL UNIQUE,
                        password_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        token_hash TEXT NOT NULL UNIQUE,
                        created_at TEXT NOT NULL,
                        expires_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()

    def register(self, email: str, password: str) -> UserRecord:
        norm_email = normalize_email(email)
        pw_hash = hash_password(password)
        now = _iso(_utc_now())
        with self._write_lock:
            with closing(self._connect()) as conn:
                try:
                    cur = conn.execute(
                        "INSERT INTO users (email, password_hash, created_at) VALUES (?, ?, ?)",
                        (norm_email, pw_hash, now),
                    )
                    user_id = int(cur.lastrowid)
                    conn.commit()
                except sqlite3.IntegrityError as exc:
                    raise FileExistsError("An account with this email already exists") from exc
        return UserRecord(id=user_id, email=norm_email, created_at=now)

    def authenticate(self, email: str, password: str) -> UserRecord | None:
        try:
            norm_email = normalize_email(email)
        except ValueError:
            return None
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (norm_email,)).fetchone()
        if row is None or not verify_password(password, row["password_hash"]):
            return None
        return UserRecord(id=int(row["id"]), email=row["email"], created_at=row["created_at"])

    def create_session(self, user_id: int) -> str:
        raw_token = secrets.token_urlsafe(32)
        token_hash = hash_session_token(raw_token)
        now = _utc_now()
        expires = now + timedelta(days=SESSION_TTL_DAYS)
        with self._write_lock:
            with closing(self._connect()) as conn:
                conn.execute(
                    "DELETE FROM sessions WHERE expires_at <= ?",
                    (_iso(now),),
                )
                conn.execute(
                    """
                    INSERT INTO sessions (user_id, token_hash, created_at, expires_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (user_id, token_hash, _iso(now), _iso(expires)),
                )
                conn.commit()
        return raw_token

    def get_user_by_session(self, raw_token: str | None) -> UserRecord | None:
        if not raw_token:
            return None
        token_hash = hash_session_token(raw_token)
        now_iso = _iso(_utc_now())
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT u.id, u.email, u.created_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at > ?
                """,
                (token_hash, now_iso),
            ).fetchone()
        if row is None:
            return None
        return UserRecord(id=int(row["id"]), email=row["email"], created_at=row["created_at"])

    def delete_session(self, raw_token: str | None) -> None:
        if not raw_token:
            return
        token_hash = hash_session_token(raw_token)
        with self._write_lock:
            with closing(self._connect()) as conn:
                conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
                conn.commit()
