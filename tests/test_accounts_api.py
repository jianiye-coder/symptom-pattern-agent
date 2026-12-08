"""Accounts, guest adoption, profile, quiet days, supplements, export and deletion through the API."""
import importlib

from fastapi.testclient import TestClient

from spa import auth
from spa.memory import MemoryStore


def _client(tmp_path, monkeypatch):
    monkeypatch.setenv("SPA_DB_PATH", str(tmp_path / "a.db"))
    import spa.api as api

    importlib.reload(api)
    return api, TestClient(api.app)


def test_password_hashing_and_sessions():
    h = auth.hash_password("correct horse battery")
    assert auth.verify_password("correct horse battery", h) and not auth.verify_password("wrong", h)
    st = MemoryStore()
    uid, tok = auth.signup(st, "A@Example.com", "correct horse battery")
    assert auth.session_user(st, tok) == uid
    assert st.session_user(tok) is None  # only the hash is stored
    assert auth.login(st, "a@example.com", "nope") is None and auth.login(st, "a@example.com", "correct horse battery")


def test_signup_adopts_guest_diary_then_delete(tmp_path, monkeypatch):
    api, c = _client(tmp_path, monkeypatch)
    g = {"X-User-Id": "guest123"}
    assert c.post("/api/demo/scattered", headers=g).json()["loaded"] > 100
    assert c.post("/api/auth/signup", json={"email": "x@example.com", "password": "short"}, headers=g).status_code == 422
    r = c.post("/api/auth/signup", json={"email": "x@example.com", "password": "a long enough pw"}, headers=g)
    assert r.status_code == 200 and auth.COOKIE in r.cookies
    me = c.get("/api/auth/me").json()
    assert me["signed_in"] and me["email"] == "x@example.com"
    assert len(c.get("/api/entries").json()["entries"]) > 100  # adopted
    assert api.store.get_entries("guest123") == []  # the guest id no longer holds it
    assert c.post("/api/demo/pem").status_code == 409  # demo can't overwrite an account
    exp = c.get("/api/export")
    assert exp.status_code == 200 and "attachment" in exp.headers["content-disposition"]
    assert c.delete("/api/account").status_code == 200
    assert api.store.user_by_email("x@example.com") is None


def test_guest_cannot_impersonate_account_ids(tmp_path, monkeypatch):
    api, c = _client(tmp_path, monkeypatch)
    assert api._uid("u_deadbeef") == "gu_deadbeef"


def test_profile_quiet_day_supplements_and_report(tmp_path, monkeypatch):
    api, c = _client(tmp_path, monkeypatch)
    h = {"X-User-Id": "g9", "X-Local-Date": "2026-12-07"}
    c.post("/api/demo/scattered", headers=h)
    p = c.put("/api/profile", json={"tracked_symptoms": ["Cheilitis", " "], "track_cycle": True}, headers=h).json()
    assert p["profile"]["tracked_symptoms"] == ["cheilitis"]
    s = c.get("/api/supplements", headers=h).json()
    assert {x["name"] for x in s["supplements"]} >= {"biotin", "probiotic"}
    assert c.post("/api/supplements", json={"name": "益生菌", "started": "2026-09-16"}, headers=h).json()["regimen"]
    lv = c.get("/api/longitudinal", headers=h).json()
    assert lv["status"] == "ok" and lv["timeline_svg"].startswith("<svg")
    ins = c.get("/api/insights", headers=h).json()
    assert len(ins["outputs"]) == 6
    html = c.get("/report?user=g9").text
    assert "Worth discussing" in html and "Symptom timeline" in html and "Supplements" in html
    r = c.post("/api/entries", json={"text": "今天腰酸背痛，例假来了", "date": "2026-12-07"}, headers=h).json()
    assert r["extraction"]["period_started"] and "2026-12-07" in c.get("/api/profile", headers=h).json()["cycle_starts"]


def test_quiet_day(tmp_path, monkeypatch):
    api, c = _client(tmp_path, monkeypatch)
    h = {"X-User-Id": "g10"}
    assert c.post("/api/quiet", json={"date": "2026-12-01"}, headers=h).json()["ok"]
    e = c.get("/api/entries", headers=h).json()["entries"]
    assert e[0]["date"] == "2026-12-01" and e[0]["symptoms"] == {}
