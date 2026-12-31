import sqlite3

import pytest
from fastapi.testclient import TestClient

import app as app_module
from keys import KeyStore, SlidingWindowRateLimiter
from portal import SESSION_COOKIE_NAME, UserStore, hash_session_token


def _fake_model(duration=3.0):
    class Segment:
        start, end, text = 0.0, duration, "hello"

    class Info:
        language = "en"

        def __init__(self):
            self.duration = duration

    class Fake:
        def transcribe(self, audio, **kwargs):
            return iter([Segment()]), Info()

    return Fake()


@pytest.fixture()
def isolated_portal(tmp_path, monkeypatch):
    db_path = tmp_path / "portal.db"
    key_store = KeyStore(db_path)
    user_store = UserStore(db_path)
    limiter = SlidingWindowRateLimiter()
    monkeypatch.setattr(app_module, "key_store", key_store)
    monkeypatch.setattr(app_module, "user_store", user_store)
    monkeypatch.setattr(app_module, "rate_limiter", limiter)
    monkeypatch.setattr(app_module, "MAX_KEYS_PER_USER", 2)
    monkeypatch.setattr(app_module, "SELF_SERVICE_MAX_RPM", 25)
    monkeypatch.setattr(app_module, "ENABLE_PORTAL", True)
    monkeypatch.setattr("app.get_model", lambda: _fake_model(3.0))
    return key_store, user_store, db_path


def test_dashboard_page_serves_html(isolated_portal):
    c = TestClient(app_module.app)
    res = c.get("/dashboard")
    assert res.status_code == 200
    assert "Developer Dashboard" in res.text


def test_auth_hashing_and_session_lifecycle(isolated_portal):
    _, _, db_path = isolated_portal
    c = TestClient(app_module.app)

    assert c.get("/v1/auth/me").status_code == 401
    assert c.post("/v1/auth/register", json={"email": "bad", "password": "password123"}).status_code == 400
    assert c.post("/v1/auth/register", json={"email": "a@example.com", "password": "short"}).status_code == 400

    reg = c.post("/v1/auth/register", json={"email": "Alice@Example.com", "password": "password123"})
    assert reg.status_code == 201
    assert reg.json()["user"]["email"] == "alice@example.com"
    raw_session = reg.cookies.get(SESSION_COOKIE_NAME)
    assert raw_session

    # Duplicate email blocked
    assert c.post("/v1/auth/register", json={"email": "alice@example.com", "password": "password123"}).status_code == 409

    # DB stores scrypt password hash and SHA-256 session hash (never raw values)
    conn = sqlite3.connect(db_path)
    try:
        pw_hash = conn.execute("SELECT password_hash FROM users").fetchone()[0]
        tok_hash = conn.execute("SELECT token_hash FROM sessions").fetchone()[0]
    finally:
        conn.close()
    assert pw_hash.startswith("scrypt$")
    assert "password123" not in pw_hash
    assert tok_hash == hash_session_token(raw_session)

    assert c.get("/v1/auth/me").status_code == 200
    assert c.post("/v1/auth/logout").status_code == 200
    assert c.get("/v1/auth/me").status_code == 401

    assert c.post("/v1/auth/login", json={"email": "alice@example.com", "password": "wrong"}).status_code == 401
    assert c.post("/v1/auth/login", json={"email": "alice@example.com", "password": "password123"}).status_code == 200
    assert c.get("/v1/auth/me").status_code == 200


def test_user_key_isolation_limits_and_usage(isolated_portal):
    alice = TestClient(app_module.app)
    bob = TestClient(app_module.app)

    assert alice.post("/v1/auth/register", json={"email": "alice@example.com", "password": "password123"}).status_code == 201
    assert bob.post("/v1/auth/register", json={"email": "bob@example.com", "password": "password123"}).status_code == 201

    # Exceeding max RPM rejected
    assert alice.post("/v1/me/keys", json={"name": "TooFast", "rate_limit_rpm": 99}).status_code == 400

    k1 = alice.post("/v1/me/keys", json={"name": "Key 1", "rate_limit_rpm": 10})
    assert k1.status_code == 201
    k1_id = k1.json()["id"]
    k1_raw = k1.json()["key"]

    k2 = alice.post("/v1/me/keys", json={"name": "Key 2", "rate_limit_rpm": 10})
    assert k2.status_code == 201

    # Active key limit reached (MAX_KEYS_PER_USER=2)
    assert alice.post("/v1/me/keys", json={"name": "Key 3", "rate_limit_rpm": 10}).status_code == 400

    # Use Alice's key on OpenAI-compatible endpoint
    tr = alice.post(
        "/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {k1_raw}"},
        files={"file": ("clip.wav", b"audio")},
    )
    assert tr.status_code == 200
    assert tr.json() == {"text": "hello"}

    alice_keys = alice.get("/v1/me/keys").json()["keys"]
    assert len(alice_keys) == 2
    assert alice_keys[0]["request_count"] == 1
    assert alice_keys[0]["total_audio_seconds"] == 3.0

    # Bob cannot see or revoke Alice's key
    assert bob.get("/v1/me/keys").json()["keys"] == []
    assert bob.delete(f"/v1/me/keys/{k1_id}").status_code == 404

    # Alice revokes Key 1 -> immediately invalidates key and frees a slot
    assert alice.delete(f"/v1/me/keys/{k1_id}").status_code == 200
    assert (
        alice.post(
            "/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {k1_raw}"},
            files={"file": ("clip.wav", b"audio")},
        ).status_code
        == 401
    )
    assert alice.post("/v1/me/keys", json={"name": "Key 3", "rate_limit_rpm": 10}).status_code == 201


def test_portal_can_be_disabled(isolated_portal, monkeypatch):
    monkeypatch.setattr(app_module, "ENABLE_PORTAL", False)
    c = TestClient(app_module.app)
    assert c.get("/dashboard").status_code == 404
    assert c.post("/v1/auth/register", json={"email": "x@example.com", "password": "password123"}).status_code == 404
    assert c.get("/v1/me/keys").status_code == 404
