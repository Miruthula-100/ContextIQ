"""
auth.py — Secure Authentication & Registration Module for ContextIQ Dashboard.

Uses Argon2id (argon2-cffi) memory-hard password hashing with per-password
salts and constant-time verification.

Supports BOTH:
  1. Administrator / preconfigured accounts from Streamlit secrets
     (`.streamlit/secrets.toml`) or `CONTEXTIQ_AUTH_*` environment variables.
  2. Public user registration persisted locally in SQLite (`data/users.db`)
     with parameterized SQL queries and Argon2id password hashes.

Never stores plain-text passwords in source code or SQLite.

CLI helper to generate a password hash safely on Windows PowerShell:
    python auth.py --hash

Security scope note:
    Designed for a locally demonstrated internship project. Streamlit
    session-state authentication does NOT replace enterprise SSO/OAuth,
    MFA, HTTPS termination, hardened cookie stores, or multi-tenant RBAC.
"""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Dict, Mapping, MutableMapping, Optional, Tuple

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError


# Session-state keys strictly namespaced for ContextIQ authentication
AUTH_KEY_FLAG = "_ciq_authenticated"
AUTH_KEY_USER = "_ciq_auth_user"
AUTH_KEY_DISPLAY = "_ciq_auth_display_name"
AUTH_KEY_TIME = "_ciq_auth_time"
AUTH_STATE_KEYS = (AUTH_KEY_FLAG, AUTH_KEY_USER, AUTH_KEY_DISPLAY, AUTH_KEY_TIME)

# Environment variable names supported as an alternative to .streamlit/secrets.toml
ENV_USERNAME = "CONTEXTIQ_AUTH_USERNAME"
ENV_PASSWORD_HASH = "CONTEXTIQ_AUTH_PASSWORD_HASH"
ENV_DISPLAY_NAME = "CONTEXTIQ_AUTH_DISPLAY_NAME"
ENV_USERS_JSON = "CONTEXTIQ_AUTH_USERS_JSON"

# Local SQLite database path (gitignored via .gitignore)
DEFAULT_USERS_DB_PATH = Path(__file__).resolve().parent / "data" / "users.db"

GENERIC_INVALID_MSG = "Invalid username or password."
MISSING_CONFIG_MSG = (
    "Authentication is not configured. Create .streamlit/secrets.toml "
    "(from .streamlit/secrets.toml.example) or set the CONTEXTIQ_AUTH_* "
    "environment variables with an Argon2id password hash."
)

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_HASHER = PasswordHasher()  # Argon2id defaults (OWASP-recommended)
# Precomputed dummy hash so unknown-username lookups spend comparable time
_DUMMY_HASH = _HASHER.hash("__contextiq_timing_guard_not_a_real_password__")


@dataclass(frozen=True)
class UserRecord:
    """In-memory representation of a configured or registered user (never exposes plaintext)."""

    username: str
    password_hash: str
    display_name: str
    source: str = "config"  # "config" (admin/secrets/env) or "sqlite" (registered user)


def is_argon2_hash(value: str) -> bool:
    """Return True only if value looks like a valid Argon2 PHC hash string."""
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return stripped.startswith(("$argon2id$", "$argon2i$", "$argon2d$")) and len(stripped) >= 40


def hash_password(plain_password: str) -> str:
    """Hash a plain-text password using Argon2id with a unique random salt."""
    if not plain_password:
        raise ValueError("Password cannot be empty.")
    return _HASHER.hash(plain_password)


def verify_password(stored_hash: str, plain_password: str) -> bool:
    """Verify a password against an Argon2 hash in constant time."""
    if not is_argon2_hash(stored_hash) or not isinstance(plain_password, str) or not plain_password:
        return False
    try:
        return bool(_HASHER.verify(stored_hash, plain_password))
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


# ---------------------------------------------------------------------------
# SQLite User Registration Store (Parameterized Queries Only)
# ---------------------------------------------------------------------------
def init_user_db(db_path: Path | str = DEFAULT_USERS_DB_PATH) -> Path:
    """Create the SQLite users database and table if they do not yet exist."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path), timeout=10)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
    return path


def validate_registration(
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
) -> Tuple[bool, str]:
    """Validate public sign-up inputs strictly without exposing password values."""
    name_clean = (full_name or "").strip()
    email_clean = (email or "").strip().lower()
    pw = password or ""
    cpw = confirm_password or ""

    if not name_clean:
        return False, "Full name is required."
    if len(name_clean) < 2:
        return False, "Full name must be at least 2 characters."
    if not email_clean:
        return False, "Email address is required."
    if len(email_clean) > 254 or not _EMAIL_RE.match(email_clean):
        return False, "Please enter a valid email address."
    if not pw:
        return False, "Password is required."
    if len(pw) < 8:
        return False, "Password must be at least 8 characters long."
    if not re.search(r"[A-Z]", pw):
        return False, "Password must include at least one uppercase letter."
    if not re.search(r"[a-z]", pw):
        return False, "Password must include at least one lowercase letter."
    if not re.search(r"[0-9]", pw):
        return False, "Password must include at least one number."
    if not re.search(r"[^A-Za-z0-9\s]", pw):
        return False, "Password must include at least one special character (e.g., !@#$%^&*)."
    if pw != cpw:
        return False, "Password and Confirm Password do not match."
    return True, ""


def _find_db_user_by_email(
    email: str, db_path: Path | str = DEFAULT_USERS_DB_PATH
) -> Optional[UserRecord]:
    """Look up a registered user in SQLite using a parameterized query."""
    path = Path(db_path)
    if not path.exists():
        return None
    norm_email = (email or "").strip().lower()
    if not norm_email:
        return None
    try:
        with closing(sqlite3.connect(str(path), timeout=10)) as conn:
            row = conn.execute(
                "SELECT full_name, email, password_hash FROM users WHERE LOWER(email) = ?",
                (norm_email,),
            ).fetchone()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    full_name, stored_email, pw_hash = row
    if not is_argon2_hash(pw_hash):
        return None
    return UserRecord(
        username=str(stored_email).strip().lower(),
        password_hash=str(pw_hash).strip(),
        display_name=str(full_name).strip(),
        source="sqlite",
    )


def has_registered_users(db_path: Path | str = DEFAULT_USERS_DB_PATH) -> bool:
    """Return True if at least one user account exists in the SQLite users table."""
    path = Path(db_path)
    if not path.exists():
        return False
    try:
        with closing(sqlite3.connect(str(path), timeout=10)) as conn:
            row = conn.execute("SELECT 1 FROM users LIMIT 1").fetchone()
            return row is not None
    except sqlite3.Error:
        return False


def register_user(
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
    db_path: Path | str = DEFAULT_USERS_DB_PATH,
) -> Tuple[bool, str, Optional[UserRecord]]:
    """
    Validate and register a new user account in SQLite using Argon2id hashing.

    Returns (success, user_message, user_record_or_none).
    Never stores or logs plain-text passwords.
    """
    ok, err = validate_registration(full_name, email, password, confirm_password)
    if not ok:
        return False, err, None

    name_clean = full_name.strip()
    email_clean = email.strip().lower()
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pw_hash = hash_password(password)

    path = init_user_db(db_path)
    try:
        with closing(sqlite3.connect(str(path), timeout=10)) as conn:
            with conn:
                existing = conn.execute(
                    "SELECT 1 FROM users WHERE LOWER(email) = ?",
                    (email_clean,),
                ).fetchone()
                if existing is not None:
                    return False, "An account with this email address already exists.", None

                conn.execute(
                    """
                    INSERT INTO users (full_name, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (name_clean, email_clean, pw_hash, created_at),
                )
    except sqlite3.IntegrityError:
        return False, "An account with this email address already exists.", None
    except sqlite3.Error:
        return False, "Unable to create account right now due to a database error.", None

    record = UserRecord(
        username=email_clean,
        password_hash=pw_hash,
        display_name=name_clean,
        source="sqlite",
    )
    return True, "Account created successfully! Please sign in with your email and password.", record


# ---------------------------------------------------------------------------
# Configured Administrator Accounts (Streamlit secrets / env vars)
# ---------------------------------------------------------------------------
def _parse_users_mapping(raw_users: Mapping[str, object]) -> Dict[str, UserRecord]:
    """
    Parse a username -> hash OR username -> {password_hash, display_name} mapping.

    Plain-text entries (non-Argon2 strings) are strictly rejected and skipped.
    """
    users: Dict[str, UserRecord] = {}
    for raw_name, raw_val in raw_users.items():
        username = str(raw_name).strip().lower()
        if not username:
            continue
        if isinstance(raw_val, str):
            if is_argon2_hash(raw_val):
                users[username] = UserRecord(
                    username=username,
                    password_hash=raw_val.strip(),
                    display_name=str(raw_name).strip(),
                    source="config",
                )
        elif isinstance(raw_val, Mapping):
            pw_hash = str(raw_val.get("password_hash", "")).strip()
            disp = str(raw_val.get("display_name", raw_name)).strip() or username
            if is_argon2_hash(pw_hash):
                users[username] = UserRecord(
                    username=username,
                    password_hash=pw_hash,
                    display_name=disp,
                    source="config",
                )
    return users


def _read_streamlit_secrets() -> Optional[Mapping[str, object]]:
    """Read st.secrets['auth']['users'] safely without failing outside Streamlit."""
    try:
        import streamlit as st  # Local import keeps auth.py usable outside Streamlit

        auth_section = st.secrets.get("auth")  # type: ignore[attr-defined]
        if isinstance(auth_section, Mapping):
            users_map = auth_section.get("users")
            if isinstance(users_map, Mapping):
                return users_map
    except Exception:
        return None
    return None


def load_configured_users(
    secrets_users: Optional[Mapping[str, object]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, UserRecord]:
    """
    Load configured hashed administrator user records from Streamlit secrets or env vars.

    Precedence:
      1. Explicit `secrets_users` argument (for unit tests)
      2. `.streamlit/secrets.toml` -> `[auth.users]`
      3. `CONTEXTIQ_AUTH_USERS_JSON` environment variable
      4. `CONTEXTIQ_AUTH_USERNAME` + `CONTEXTIQ_AUTH_PASSWORD_HASH` env vars
    """
    if secrets_users is not None:
        return _parse_users_mapping(secrets_users)

    st_users = _read_streamlit_secrets()
    if st_users is not None:
        parsed = _parse_users_mapping(st_users)
        if parsed:
            return parsed

    active_env = env if env is not None else os.environ

    users_json = active_env.get(ENV_USERS_JSON, "").strip()
    if users_json:
        try:
            loaded = json.loads(users_json)
            if isinstance(loaded, Mapping):
                parsed = _parse_users_mapping(loaded)
                if parsed:
                    return parsed
        except json.JSONDecodeError:
            pass

    single_user = active_env.get(ENV_USERNAME, "").strip()
    single_hash = active_env.get(ENV_PASSWORD_HASH, "").strip()
    if single_user and is_argon2_hash(single_hash):
        display = active_env.get(ENV_DISPLAY_NAME, "").strip() or single_user
        return {
            single_user.lower(): UserRecord(
                username=single_user.lower(),
                password_hash=single_hash,
                display_name=display,
                source="config",
            )
        }

    return {}


def authenticate_user(
    username: str,
    password: str,
    secrets_users: Optional[Mapping[str, object]] = None,
    env: Optional[Mapping[str, str]] = None,
    db_path: Optional[Path | str] = DEFAULT_USERS_DB_PATH,
) -> Tuple[bool, str, Optional[UserRecord]]:
    """
    Authenticate an email/username and password against configured admin accounts
    AND registered SQLite user accounts using Argon2id constant-time verification.

    Returns (success, safe_message, user_record_or_none).
    Never reveals whether an email/username exists or exposes hashes/secrets.
    """
    config_users = load_configured_users(secrets_users=secrets_users, env=env)
    db_has_any = has_registered_users(db_path) if db_path is not None else False

    if not config_users and not db_has_any:
        return False, MISSING_CONFIG_MSG, None

    norm_user = (username or "").strip().lower()
    if not norm_user or not password:
        return False, GENERIC_INVALID_MSG, None

    # Check configured admin accounts first, then SQLite registered users
    record = config_users.get(norm_user)
    if record is None and db_path is not None:
        record = _find_db_user_by_email(norm_user, db_path=db_path)

    if record is None:
        # Equalize timing for unknown usernames/emails using a dummy Argon2 verify
        verify_password(_DUMMY_HASH, password)
        return False, GENERIC_INVALID_MSG, None

    if verify_password(record.password_hash, password):
        return True, "", record

    return False, GENERIC_INVALID_MSG, None


# ---------------------------------------------------------------------------
# Streamlit Session-State Helpers
# ---------------------------------------------------------------------------
def init_auth_state(session_state: MutableMapping[str, object]) -> None:
    """Initialize auth keys ONLY when absent so reruns preserve login status."""
    if AUTH_KEY_FLAG not in session_state:
        session_state[AUTH_KEY_FLAG] = False
    if AUTH_KEY_USER not in session_state:
        session_state[AUTH_KEY_USER] = ""
    if AUTH_KEY_DISPLAY not in session_state:
        session_state[AUTH_KEY_DISPLAY] = ""
    if AUTH_KEY_TIME not in session_state:
        session_state[AUTH_KEY_TIME] = ""


def is_authenticated(session_state: Mapping[str, object]) -> bool:
    """Return True strictly when session state holds a verified authenticated user."""
    return bool(session_state.get(AUTH_KEY_FLAG, False)) and bool(
        str(session_state.get(AUTH_KEY_USER, "")).strip()
    )


def set_authenticated_user(session_state: MutableMapping[str, object], user: UserRecord) -> None:
    """Persist minimal non-sensitive authenticated identity in session state."""
    session_state[AUTH_KEY_FLAG] = True
    session_state[AUTH_KEY_USER] = user.username
    session_state[AUTH_KEY_DISPLAY] = user.display_name
    session_state[AUTH_KEY_TIME] = datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_current_user_display(session_state: Mapping[str, object]) -> str:
    """Return display label for the signed-in user (never exposes secrets)."""
    return str(session_state.get(AUTH_KEY_DISPLAY) or session_state.get(AUTH_KEY_USER) or "User")


def logout(session_state: MutableMapping[str, object]) -> None:
    """Clear all authentication-related session state cleanly."""
    for key in AUTH_STATE_KEYS:
        if key in session_state:
            del session_state[key]
    session_state[AUTH_KEY_FLAG] = False


# ---------------------------------------------------------------------------
# CLI Helper: generate Argon2id hash securely without echoing password
# ---------------------------------------------------------------------------
def _cli_main() -> int:
    parser = argparse.ArgumentParser(
        description="ContextIQ Auth Helper — generate Argon2id password hashes safely."
    )
    parser.add_argument(
        "--hash",
        action="store_true",
        help="Prompt for a password (hidden input) and print its Argon2id hash.",
    )
    args = parser.parse_args()
    if args.hash:
        pw1 = getpass.getpass("Enter password to hash (hidden): ")
        if len(pw1) < 8:
            print("Error: Choose a password with at least 8 characters.")
            return 1
        pw2 = getpass.getpass("Confirm password (hidden): ")
        if pw1 != pw2:
            print("Error: Passwords do not match.")
            return 1
        print("\nArgon2id hash (paste into .streamlit/secrets.toml or env var):")
        print(hash_password(pw1))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
