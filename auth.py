"""
Authentication & Role-Based Access Control (Admin + Normal User) for MarketPulse.
Uses SQLite + PBKDF2-SHA256 password hashing + HMAC-signed HttpOnly session tokens.
"""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import tempfile
import time
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent


def _resolve_db_path() -> Path:
    env_path = os.environ.get("AUTH_DB_PATH")
    if env_path:
        return Path(env_path)
    if os.environ.get("VERCEL") or not os.access(str(BASE_DIR), os.W_OK):
        return Path(tempfile.gettempdir()) / "marketpulse_users.db"
    return BASE_DIR / "users.db"


DB_PATH = _resolve_db_path()

SESSION_COOKIE_NAME = "mp_session"
SESSION_TTL_SECONDS = 86400 * 7  # 7 days

_db_lock = Lock()
_SESSION_SECRET = os.environ.get("MP_SESSION_SECRET") or secrets.token_hex(32)
_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_-]{3,32}$")


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _hash_password(password: str, salt_hex: Optional[str] = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"{salt.hex()}:{dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, dk_hex = stored_hash.split(":", 1)
        candidate = _hash_password(password, salt_hex=salt_hex)
        return hmac.compare_digest(candidate, f"{salt_hex}:{dk_hex}")
    except Exception:
        return False


def init_auth_db() -> None:
    """Initializes the users, sessions, and persistent secret tables and seeds default accounts."""
    global _SESSION_SECRET
    with _db_lock:
        conn = _get_conn()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                )
                """
            )
            if not os.environ.get("MP_SESSION_SECRET"):
                row_sec = conn.execute("SELECT v FROM meta WHERE k = 'session_secret'").fetchone()
                if row_sec is not None:
                    _SESSION_SECRET = row_sec["v"]
                else:
                    conn.execute("INSERT INTO meta (k, v) VALUES ('session_secret', ?)", (_SESSION_SECRET,))

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin', 'user')),
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    expires_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS revoked_tokens (
                    token_hash TEXT PRIMARY KEY,
                    expires_at REAL NOT NULL
                )
                """
            )
            now = time.time()

            admin_user = os.environ.get("ADMIN_USERNAME", "admin").strip().lower()
            admin_pass = os.environ.get("ADMIN_PASSWORD", "admin123")
            cur = conn.execute("SELECT id FROM users WHERE username = ?", (admin_user,))
            if cur.fetchone() is None:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role, is_active, created_at) VALUES (?, ?, 'admin', 1, ?)",
                    (admin_user, _hash_password(admin_pass), now),
                )

            demo_user = "user"
            cur_u = conn.execute("SELECT id FROM users WHERE username = ?", (demo_user,))
            if cur_u.fetchone() is None:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role, is_active, created_at) VALUES (?, ?, 'user', 1, ?)",
                    (demo_user, _hash_password("user123"), now),
                )

            conn.commit()
        finally:
            conn.close()


def register_user(username: str, password: str) -> Dict[str, Any]:
    """Registers a new normal user ('user' role). Raises ValueError on invalid or duplicate input."""
    uname = username.strip().lower()
    if not _USERNAME_RE.match(uname):
        raise ValueError("Username must be 3–32 characters (letters, numbers, '_' or '-').")
    if len(password) < 6 or len(password) > 128:
        raise ValueError("Password must be between 6 and 128 characters.")

    with _db_lock:
        conn = _get_conn()
        try:
            cur = conn.execute("SELECT id FROM users WHERE username = ?", (uname,))
            if cur.fetchone() is not None:
                raise ValueError(f"Username '{uname}' is already taken.")
            now = time.time()
            conn.execute(
                "INSERT INTO users (username, password_hash, role, is_active, created_at) VALUES (?, ?, 'user', 1, ?)",
                (uname, _hash_password(password), now),
            )
            conn.commit()
            return {"username": uname, "role": "user"}
        finally:
            conn.close()


def authenticate_user(username: str, password: str, expected_role: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """
    Verifies username & password. If expected_role ('admin' or 'user') is provided,
    requires the account's role to match so Admin Login and Normal Login remain distinct.
    """
    uname = username.strip().lower()
    if not uname or not password:
        return None
    with _db_lock:
        conn = _get_conn()
        try:
            row = conn.execute(
                "SELECT username, password_hash, role, is_active FROM users WHERE username = ?",
                (uname,),
            ).fetchone()
            if row is None or not row["is_active"]:
                return None
            if expected_role and row["role"] != expected_role:
                return None
            if not _verify_password(password, row["password_hash"]):
                return None
            return {"username": row["username"], "role": row["role"]}
        finally:
            conn.close()


def create_session(username: str, role: str) -> str:
    """Creates a stateless HMAC-signed session token (also persisted in SQLite for revocation)."""
    expires_at = int(time.time() + SESSION_TTL_SECONDS)
    payload_obj = {"u": username, "r": role, "exp": expires_at, "jti": secrets.token_hex(8)}
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")).decode("ascii").rstrip("=")
    sig = hmac.new(_SESSION_SECRET.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    token = f"{payload_b64}.{sig}"
    with _db_lock:
        conn = _get_conn()
        try:
            conn.execute(
                "INSERT INTO sessions (token, username, role, expires_at) VALUES (?, ?, ?, ?)",
                (token, username, role, expires_at),
            )
            conn.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
            conn.commit()
        finally:
            conn.close()
    return token


def get_session_user(token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Validates an HMAC-signed session token and checks active user status."""
    if not token or "." not in token:
        return None
    payload_b64, sig = token.rsplit(".", 1)
    expected_sig = hmac.new(_SESSION_SECRET.encode("utf-8"), payload_b64.encode("utf-8"), hashlib.sha256).hexdigest()[:24]
    if not hmac.compare_digest(sig, expected_sig):
        return None

    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if payload.get("exp", 0) < time.time():
            return None
        username = payload["u"]
        role = payload["r"]
    except Exception:
        return None

    with _db_lock:
        conn = _get_conn()
        try:
            tok_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
            rev_row = conn.execute("SELECT 1 FROM revoked_tokens WHERE token_hash = ?", (tok_hash,)).fetchone()
            if rev_row is not None:
                return None
            u_row = conn.execute("SELECT is_active FROM users WHERE username = ?", (username,)).fetchone()
            if u_row is not None and not u_row["is_active"]:
                return None
            return {"username": username, "role": role}
        finally:
            conn.close()


def revoke_session(token: Optional[str]) -> None:
    if not token:
        return
    tok_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    with _db_lock:
        conn = _get_conn()
        try:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.execute(
                "INSERT OR IGNORE INTO revoked_tokens (token_hash, expires_at) VALUES (?, ?)",
                (tok_hash, time.time() + SESSION_TTL_SECONDS),
            )
            conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (time.time(),))
            conn.commit()
        finally:
            conn.close()


def list_users() -> List[Dict[str, Any]]:
    """Lists all registered accounts (for Admin Panel, excluding password hashes)."""
    with _db_lock:
        conn = _get_conn()
        try:
            rows = conn.execute(
                "SELECT username, role, is_active, created_at FROM users ORDER BY role ASC, created_at DESC"
            ).fetchall()
            return [
                {
                    "username": r["username"],
                    "role": r["role"],
                    "is_active": bool(r["is_active"]),
                    "created_at": r["created_at"],
                }
                for r in rows
            ]
        finally:
            conn.close()


def toggle_user_active(target_username: str, acting_admin: str) -> Dict[str, Any]:
    """Enables or disables a normal user account (cannot disable self or other admins)."""
    uname = target_username.strip().lower()
    if uname == acting_admin.strip().lower():
        raise ValueError("Cannot disable your own active admin account.")
    with _db_lock:
        conn = _get_conn()
        try:
            row = conn.execute("SELECT username, role, is_active FROM users WHERE username = ?", (uname,)).fetchone()
            if row is None:
                raise KeyError(f"User '{uname}' not found.")
            if row["role"] == "admin":
                raise ValueError("Cannot disable an admin account.")
            new_state = 0 if row["is_active"] else 1
            conn.execute("UPDATE users SET is_active = ? WHERE username = ?", (new_state, uname))
            if new_state == 0:
                conn.execute("DELETE FROM sessions WHERE username = ?", (uname,))
            conn.commit()
            return {"username": uname, "is_active": bool(new_state)}
        finally:
            conn.close()
