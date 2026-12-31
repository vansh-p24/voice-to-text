"""SQLite-backed API key store, hashing, allowlist checks, rate limiting, and usage tracking."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import secrets
import sqlite3
import threading
import time
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

KEY_PREFIX_TAG = "stt_live_"
RATE_WINDOW_SECONDS = 60.0


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Return (raw_key, key_prefix, key_hash). Raw key is shown only once."""
    raw_key = f"{KEY_PREFIX_TAG}{secrets.token_urlsafe(24)}"
    return raw_key, raw_key[: len(KEY_PREFIX_TAG) + 8], hash_api_key(raw_key)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_origins(origins: list[str] | None) -> list[str]:
    if not origins:
        return []
    result: list[str] = []
    for item in origins:
        val = item.strip().rstrip("/").lower()
        if not val:
            continue
        if not (val.startswith("http://") or val.startswith("https://")):
            raise ValueError(f"Invalid origin (must start with http:// or https://): {item}")
        if val not in result:
            result.append(val)
    return result


def normalize_ips(ips: list[str] | None) -> list[str]:
    if not ips:
        return []
    result: list[str] = []
    for item in ips:
        val = item.strip()
        if not val:
            continue
        try:
            net = ipaddress.ip_network(val, strict=False)
        except ValueError as exc:
            raise ValueError(f"Invalid IP or CIDR: {item}") from exc
        normalized = str(net)
        if normalized not in result:
            result.append(normalized)
    return result


@dataclass(frozen=True)
class ApiKeyRecord:
    id: int | None
    name: str
    key_prefix: str
    rate_limit_rpm: int
    allowed_origins: tuple[str, ...]
    allowed_ips: tuple[str, ...]
    request_count: int
    total_audio_seconds: float
    created_at: str
    last_used_at: str | None
    revoked_at: str | None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "key_prefix": self.key_prefix,
            "rate_limit_rpm": self.rate_limit_rpm,
            "allowed_origins": list(self.allowed_origins),
            "allowed_ips": list(self.allowed_ips),
            "request_count": self.request_count,
            "total_audio_seconds": round(self.total_audio_seconds, 2),
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "revoked_at": self.revoked_at,
        }


def check_allowlists(
    record: ApiKeyRecord,
    *,
    origin: str | None,
    client_ip: str | None,
) -> str | None:
    """Return an error message if origin/IP is disallowed, else None."""
    if record.allowed_origins:
        norm_origin = (origin or "").strip().rstrip("/").lower()
        if not norm_origin or norm_origin not in record.allowed_origins:
            return "Origin not allowed for this API key"

    if record.allowed_ips:
        if not client_ip:
            return "Client IP could not be determined for this API key"
        try:
            addr = ipaddress.ip_address(client_ip.strip())
        except ValueError:
            return "Client IP could not be determined for this API key"
        if not any(addr in ipaddress.ip_network(entry, strict=False) for entry in record.allowed_ips):
            return "IP address not allowed for this API key"

    return None


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-key requests-per-minute limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, bucket_key: str, limit_rpm: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        if limit_rpm <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - RATE_WINDOW_SECONDS
        with self._lock:
            dq = self._buckets.get(bucket_key)
            if dq is None:
                dq = deque()
                self._buckets[bucket_key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit_rpm:
                retry_after = max(1, int(math.ceil(RATE_WINDOW_SECONDS - (now - dq[0]))))
                return False, retry_after
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


class KeyStore:
    """Thread-safe SQLite store for API keys and usage metrics."""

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
                    CREATE TABLE IF NOT EXISTS api_keys (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        key_prefix TEXT NOT NULL,
                        key_hash TEXT NOT NULL UNIQUE,
                        rate_limit_rpm INTEGER NOT NULL DEFAULT 60,
                        allowed_origins TEXT NOT NULL DEFAULT '[]',
                        allowed_ips TEXT NOT NULL DEFAULT '[]',
                        request_count INTEGER NOT NULL DEFAULT 0,
                        total_audio_seconds REAL NOT NULL DEFAULT 0.0,
                        created_at TEXT NOT NULL,
                        last_used_at TEXT,
                        revoked_at TEXT
                    )
                    """
                )
                conn.commit()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ApiKeyRecord:
        return ApiKeyRecord(
            id=int(row["id"]),
            name=row["name"],
            key_prefix=row["key_prefix"],
            rate_limit_rpm=int(row["rate_limit_rpm"]),
            allowed_origins=tuple(json.loads(row["allowed_origins"])),
            allowed_ips=tuple(json.loads(row["allowed_ips"])),
            request_count=int(row["request_count"]),
            total_audio_seconds=float(row["total_audio_seconds"]),
            created_at=row["created_at"],
            last_used_at=row["last_used_at"],
            revoked_at=row["revoked_at"],
        )

    def create_key(
        self,
        name: str,
        *,
        rate_limit_rpm: int = 60,
        allowed_origins: list[str] | None = None,
        allowed_ips: list[str] | None = None,
    ) -> tuple[str, ApiKeyRecord]:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Key name must not be empty")
        if rate_limit_rpm < 0:
            raise ValueError("rate_limit_rpm must be >= 0 (0 = unlimited)")
        origins = normalize_origins(allowed_origins)
        ips = normalize_ips(allowed_ips)

        raw_key, key_prefix, key_hash = generate_api_key()
        now = _utc_now_iso()

        with self._write_lock:
            with closing(self._connect()) as conn:
                cur = conn.execute(
                    """
                    INSERT INTO api_keys (
                        name, key_prefix, key_hash, rate_limit_rpm,
                        allowed_origins, allowed_ips, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_name,
                        key_prefix,
                        key_hash,
                        rate_limit_rpm,
                        json.dumps(origins),
                        json.dumps(ips),
                        now,
                    ),
                )
                key_id = int(cur.lastrowid)
                conn.commit()
                row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
        return raw_key, self._row_to_record(row)

    def verify_key(self, raw_key: str) -> ApiKeyRecord | None:
        """Look up an active (non-revoked) API key by raw value."""
        if not raw_key:
            return None
        key_hash = hash_api_key(raw_key)
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (key_hash,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def list_keys(self, include_revoked: bool = True) -> list[ApiKeyRecord]:
        query = "SELECT * FROM api_keys"
        if not include_revoked:
            query += " WHERE revoked_at IS NULL"
        query += " ORDER BY id ASC"
        with closing(self._connect()) as conn:
            rows = conn.execute(query).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_key(self, key_id: int) -> ApiKeyRecord | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def update_key(
        self,
        key_id: int,
        *,
        name: str | None = None,
        rate_limit_rpm: int | None = None,
        allowed_origins: list[str] | None = None,
        allowed_ips: list[str] | None = None,
    ) -> ApiKeyRecord | None:
        updates: list[str] = []
        params: list[object] = []

        if name is not None:
            clean_name = name.strip()
            if not clean_name:
                raise ValueError("Key name must not be empty")
            updates.append("name = ?")
            params.append(clean_name)
        if rate_limit_rpm is not None:
            if rate_limit_rpm < 0:
                raise ValueError("rate_limit_rpm must be >= 0 (0 = unlimited)")
            updates.append("rate_limit_rpm = ?")
            params.append(rate_limit_rpm)
        if allowed_origins is not None:
            updates.append("allowed_origins = ?")
            params.append(json.dumps(normalize_origins(allowed_origins)))
        if allowed_ips is not None:
            updates.append("allowed_ips = ?")
            params.append(json.dumps(normalize_ips(allowed_ips)))

        with self._write_lock:
            with closing(self._connect()) as conn:
                if updates:
                    params.append(key_id)
                    cur = conn.execute(
                        f"UPDATE api_keys SET {', '.join(updates)} WHERE id = ?",
                        params,
                    )
                    if cur.rowcount == 0:
                        return None
                    conn.commit()
                row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def revoke_key(self, key_id: int) -> ApiKeyRecord | None:
        now = _utc_now_iso()
        with self._write_lock:
            with closing(self._connect()) as conn:
                row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
                if row is None:
                    return None
                if row["revoked_at"] is None:
                    conn.execute(
                        "UPDATE api_keys SET revoked_at = ? WHERE id = ?",
                        (now, key_id),
                    )
                    conn.commit()
                    row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
        return self._row_to_record(row)

    def record_usage(self, key_id: int, audio_seconds: float) -> None:
        seconds = max(0.0, float(audio_seconds))
        now = _utc_now_iso()
        with self._write_lock:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    UPDATE api_keys
                    SET request_count = request_count + 1,
                        total_audio_seconds = total_audio_seconds + ?,
                        last_used_at = ?
                    WHERE id = ?
                    """,
                    (seconds, now, key_id),
                )
                conn.commit()
