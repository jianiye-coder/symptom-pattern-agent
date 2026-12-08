"""Accounts: email + password, server-side sessions in an httpOnly cookie.

* Passwords are hashed with scrypt (stdlib), a random 16-byte salt per user, constant-time compare.
* Session tokens are 32 random bytes; only their SHA-256 is stored, so a database leak doesn't leak
  live sessions. Sessions last 30 days.
* Anonymous use still works: a guest is identified by a random id the browser keeps. Signing up can
  move that guest diary into the new account.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import re
import secrets
from typing import Optional

from .memory import USER_TABLES, MemoryStore

SESSION_DAYS = 30
COOKIE = "sn_session"
EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}\.[A-Za-z]{2,}$")
MIN_PASSWORD = 10
_N, _R, _P = 2 ** 14, 8, 1


def hash_password(pw: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(pw.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(pw: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, dk = stored.split("$")
        got = hashlib.scrypt(pw.encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p), dklen=32)
        return hmac.compare_digest(got, base64.b64decode(dk))
    except (ValueError, TypeError):
        return False


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def validate(email: str, password: str) -> Optional[str]:
    if not EMAIL_RE.match(email or ""):
        return "Enter a valid email address."
    if len(password or "") < MIN_PASSWORD:
        return f"Use at least {MIN_PASSWORD} characters for the password."
    return None


def signup(store: MemoryStore, email: str, password: str, guest_id: Optional[str] = None) -> tuple[str, str]:
    """Create the account (optionally adopting the guest diary). Returns (user_id, session token)."""
    email = email.strip().lower()
    if store.user_by_email(email):
        raise ValueError("An account with this email already exists.")
    user_id = "u_" + secrets.token_hex(8)
    store.create_user(user_id, email, hash_password(password))
    if guest_id and guest_id != "demo":
        move_user(store, guest_id, user_id)
    return user_id, new_session(store, user_id)


def login(store: MemoryStore, email: str, password: str) -> Optional[tuple[str, str]]:
    u = store.user_by_email(email.strip().lower())
    if u is None:
        hash_password(password)  # same work either way, so timing doesn't reveal which emails exist
        return None
    if not verify_password(password, u["pw_hash"]):
        return None
    return u["user_id"], new_session(store, u["user_id"])


def new_session(store: MemoryStore, user_id: str) -> str:
    token = secrets.token_urlsafe(32)
    exp = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=SESSION_DAYS)).isoformat(timespec="seconds")
    store.add_session(token_hash(token), user_id, exp)
    return token


def session_user(store: MemoryStore, token: Optional[str]) -> Optional[str]:
    return store.session_user(token_hash(token)) if token else None


def move_user(store: MemoryStore, old: str, new: str) -> None:
    """Re-own every row of a guest's data. Rows that would collide (same day in both) keep the new owner's."""
    with store._lock:
        for t in USER_TABLES:
            store._conn.execute(f"UPDATE OR IGNORE {t} SET user_id=? WHERE user_id=?", (new, old))
            store._conn.execute(f"DELETE FROM {t} WHERE user_id=?", (old,))
        store._conn.commit()
