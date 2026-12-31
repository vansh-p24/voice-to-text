import os
import sqlite3
import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import app as app_module
from keys import KeyStore, SlidingWindowRateLimiter, hash_api_key

client = TestClient(app_module.app)
ADMIN_HEADER = {"X-API-Key": "dev-admin-key"}


def _fake_model(duration=2.5):
    class Segment:
        start, end, text = 0.0, duration, " hi "

    class Info:
        language = "en"

        def __init__(self):
            self.duration = duration

    class Fake:
        def transcribe(self, audio, **kwargs):
            return iter([Segment()]), Info()

    return Fake()


@pytest.fixture()
def isolated_store(tmp_path, monkeypatch):
    store = KeyStore(tmp_path / "keys.db")
    limiter = SlidingWindowRateLimiter()
    monkeypatch.setattr(app_module, "key_store", store)
    monkeypatch.setattr(app_module, "rate_limiter", limiter)
    monkeypatch.setattr("app.get_model", lambda: _fake_model(2.5))
    return store


def test_admin_requires_admin_key(isolated_store):
    assert client.get("/v1/admin/keys").status_code == 401
    assert client.get("/v1/admin/keys", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v1/admin/keys", headers={"Authorization": "Bearer dev-admin-key"}).status_code == 200
    assert client.get("/v1/admin/keys", headers=ADMIN_HEADER).status_code == 200


def test_key_lifecycle_hashed_storage_and_usage(isolated_store):
    create = client.post(
        "/v1/admin/keys",
        headers=ADMIN_HEADER,
        json={"name": "Acme App", "rate_limit_rpm": 10},
    )
    assert create.status_code == 201
    created = create.json()
    raw_key = created["key"]
    key_id = created["id"]
    assert raw_key.startswith("stt_live_")
    assert created["key_prefix"] == raw_key[: len("stt_live_") + 8]

    # DB stores only SHA-256 hash, never raw key
    conn = sqlite3.connect(isolated_store.db_path)
    try:
        stored_hash = conn.execute("SELECT key_hash FROM api_keys WHERE id = ?", (key_id,)).fetchone()[0]
    finally:
        conn.close()
    assert stored_hash == hash_api_key(raw_key)
    assert raw_key not in stored_hash

    # List/get never expose raw key or hash
    listed = client.get("/v1/admin/keys", headers=ADMIN_HEADER).json()["keys"]
    assert len(listed) == 1
    assert "key" not in listed[0]
    assert "key_hash" not in listed[0]

    # Works with both X-API-Key and Authorization: Bearer
    r1 = client.post(
        "/v1/transcribe",
        headers={"X-API-Key": raw_key},
        files={"file": ("a.wav", b"audio")},
    )
    assert r1.status_code == 200
    r2 = client.post(
        "/v1/transcribe",
        headers={"Authorization": f"Bearer {raw_key}"},
        files={"file": ("a.wav", b"audio")},
    )
    assert r2.status_code == 200

    # Usage recorded
    meta = client.get(f"/v1/admin/keys/{key_id}", headers=ADMIN_HEADER).json()
    assert meta["request_count"] == 2
    assert meta["total_audio_seconds"] == 5.0
    assert meta["last_used_at"] is not None

    # Update name and rate limit
    upd = client.patch(
        f"/v1/admin/keys/{key_id}",
        headers=ADMIN_HEADER,
        json={"name": "Acme v2", "rate_limit_rpm": 50},
    )
    assert upd.status_code == 200
    assert upd.json()["name"] == "Acme v2"
    assert upd.json()["rate_limit_rpm"] == 50

    # Revoke blocks transcription immediately
    rev = client.delete(f"/v1/admin/keys/{key_id}", headers=ADMIN_HEADER)
    assert rev.status_code == 200
    assert rev.json()["revoked_at"] is not None
    r3 = client.post(
        "/v1/transcribe",
        headers={"Authorization": f"Bearer {raw_key}"},
        files={"file": ("a.wav", b"audio")},
    )
    assert r3.status_code == 401

    assert client.get("/v1/admin/keys/9999", headers=ADMIN_HEADER).status_code == 404
    assert client.delete("/v1/admin/keys/9999", headers=ADMIN_HEADER).status_code == 404


def test_per_key_rate_limit(isolated_store):
    raw_key = client.post(
        "/v1/admin/keys",
        headers=ADMIN_HEADER,
        json={"name": "Limited", "rate_limit_rpm": 2},
    ).json()["key"]

    headers = {"Authorization": f"Bearer {raw_key}"}
    assert client.post("/v1/transcribe", headers=headers, files={"file": ("a", b"x")}).status_code == 200
    assert client.post("/v1/transcribe", headers=headers, files={"file": ("a", b"x")}).status_code == 200
    third = client.post("/v1/transcribe", headers=headers, files={"file": ("a", b"x")})
    assert third.status_code == 429
    assert int(third.headers["retry-after"]) >= 1


def test_origin_and_ip_allowlists(isolated_store):
    create = client.post(
        "/v1/admin/keys",
        headers=ADMIN_HEADER,
        json={
            "name": "Restricted",
            "allowed_origins": ["https://Example.com/"],
            "allowed_ips": ["127.0.0.1", "10.0.0.0/8"],
        },
    )
    assert create.status_code == 201
    key_id = create.json()["id"]
    raw_key = create.json()["key"]

    # Missing Origin blocked
    assert (
        client.post("/v1/transcribe", headers={"X-API-Key": raw_key}, files={"file": ("a", b"x")}).status_code
        == 403
    )
    # Wrong Origin blocked
    assert (
        client.post(
            "/v1/transcribe",
            headers={"X-API-Key": raw_key, "Origin": "https://evil.example"},
            files={"file": ("a", b"x")},
        ).status_code
        == 403
    )
    # TestClient client.host is "testclient", which is not in 127.0.0.1 / 10.0.0.0/8
    assert (
        client.post(
            "/v1/transcribe",
            headers={"X-API-Key": raw_key, "Origin": "https://example.com"},
            files={"file": ("a", b"x")},
        ).status_code
        == 403
    )

    # Clear IP allowlist -> matching normalized Origin succeeds
    upd = client.patch(
        f"/v1/admin/keys/{key_id}",
        headers=ADMIN_HEADER,
        json={"allowed_ips": []},
    )
    assert upd.status_code == 200
    assert upd.json()["allowed_ips"] == []
    assert (
        client.post(
            "/v1/transcribe",
            headers={"X-API-Key": raw_key, "Origin": "https://example.com"},
            files={"file": ("a", b"x")},
        ).status_code
        == 200
    )


def test_admin_rejects_invalid_allowlist_entries(isolated_store):
    assert (
        client.post(
            "/v1/admin/keys",
            headers=ADMIN_HEADER,
            json={"name": "BadOrigin", "allowed_origins": ["not-a-url"]},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/v1/admin/keys",
            headers=ADMIN_HEADER,
            json={"name": "BadIP", "allowed_ips": ["999.999.1.1"]},
        ).status_code
        == 400
    )


def test_cli_manage_keys(tmp_path):
    db = str(tmp_path / "cli.db")
    base = [sys.executable, "manage_keys.py", "--db", db]

    c = subprocess.run(
        base + ["create", "CLI Client", "--rpm", "15", "--origin", "https://cli.example"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "stt_live_" in c.stdout

    ls = subprocess.run(base + ["list"], capture_output=True, text=True, check=True)
    assert "CLI Client" in ls.stdout

    upd = subprocess.run(base + ["update", "1", "--rpm", "42", "--origins", ""], capture_output=True, text=True, check=True)
    assert '"rate_limit_rpm": 42' in upd.stdout
    assert '"allowed_origins": []' in upd.stdout

    rev = subprocess.run(base + ["revoke", "1"], capture_output=True, text=True, check=True)
    assert "Revoked key id=1" in rev.stdout


def test_production_env_guards(tmp_path):
    base_env = {**os.environ, "KEYS_DB_PATH": str(tmp_path / "prod.db")}
    r_missing = subprocess.run(
        [sys.executable, "-c", "import app"],
        env={**base_env, "ENV": "production", "ADMIN_API_KEY": ""},
        capture_output=True,
        text=True,
    )
    assert r_missing.returncode != 0
    assert "ADMIN_API_KEY" in r_missing.stderr

    r_dev = subprocess.run(
        [sys.executable, "-c", "import app"],
        env={**base_env, "ENV": "production", "ADMIN_API_KEY": "dev-admin-key"},
        capture_output=True,
        text=True,
    )
    assert r_dev.returncode != 0

    r_ok = subprocess.run(
        [sys.executable, "-c", "import app; print(app.SERVE_STATIC, app.API_KEY == '')"],
        env={**base_env, "ENV": "production", "ADMIN_API_KEY": "strong-admin-secret-value"},
        capture_output=True,
        text=True,
    )
    assert r_ok.returncode == 0
    assert r_ok.stdout.strip() == "False True"
