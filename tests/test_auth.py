"""Unit & AppTest security tests for ContextIQ Login + SQLite Sign Up (auth.py & dashboard/app.py)."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from auth import (
    AUTH_KEY_DISPLAY,
    AUTH_KEY_FLAG,
    AUTH_KEY_TIME,
    AUTH_KEY_USER,
    AUTH_STATE_KEYS,
    ENV_PASSWORD_HASH,
    ENV_USERNAME,
    GENERIC_INVALID_MSG,
    MISSING_CONFIG_MSG,
    authenticate_user,
    has_registered_users,
    hash_password,
    init_auth_state,
    init_user_db,
    is_authenticated,
    is_argon2_hash,
    load_configured_users,
    logout,
    register_user,
    set_authenticated_user,
    validate_registration,
    verify_password,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


class TestAuthModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_pw = "ContextIQ!TestPass2026"
        cls.sample_hash = hash_password(cls.sample_pw)
        cls.secrets_users = {
            "analyst": {
                "password_hash": cls.sample_hash,
                "display_name": "ContextIQ Analyst",
            }
        }

    # --- Existing Administrator Auth Tests (preserved) ---
    def test_valid_admin_credentials_authenticate_successfully(self):
        ok, msg, user = authenticate_user(
            "analyst", self.sample_pw, secrets_users=self.secrets_users, db_path=None
        )
        self.assertTrue(ok)
        self.assertEqual(msg, "")
        self.assertIsNotNone(user)
        assert user is not None
        self.assertEqual(user.username, "analyst")
        self.assertEqual(user.display_name, "ContextIQ Analyst")
        self.assertEqual(user.source, "config")

        env = {ENV_USERNAME: "EnvUser", ENV_PASSWORD_HASH: self.sample_hash}
        ok_env, _, user_env = authenticate_user(
            "envuser", self.sample_pw, env=env, db_path=None
        )
        self.assertTrue(ok_env)
        assert user_env is not None
        self.assertEqual(user_env.username, "envuser")

    def test_invalid_password_and_unknown_username_generic_message(self):
        ok1, msg1, u1 = authenticate_user(
            "analyst", "WrongPassword123!", secrets_users=self.secrets_users, db_path=None
        )
        ok2, msg2, u2 = authenticate_user(
            "nonexistent@example.com", self.sample_pw, secrets_users=self.secrets_users, db_path=None
        )
        self.assertFalse(ok1)
        self.assertFalse(ok2)
        self.assertIsNone(u1)
        self.assertIsNone(u2)
        self.assertEqual(msg1, GENERIC_INVALID_MSG)
        self.assertEqual(msg2, GENERIC_INVALID_MSG)
        self.assertNotIn(self.sample_hash, msg1)

    def test_passwords_not_stored_as_plaintext_and_plaintext_config_rejected(self):
        h1 = hash_password(self.sample_pw)
        h2 = hash_password(self.sample_pw)
        self.assertNotEqual(h1, self.sample_pw)
        self.assertNotIn(self.sample_pw, h1)
        self.assertNotEqual(h1, h2)
        self.assertTrue(is_argon2_hash(h1))
        self.assertTrue(verify_password(h1, self.sample_pw))
        self.assertFalse(verify_password(h1, "wrong"))

        bad_cfg = {"baduser": "plain_text_password_should_not_work"}
        self.assertEqual(load_configured_users(secrets_users=bad_cfg), {})
        ok, msg, _ = authenticate_user(
            "baduser", "plain_text_password_should_not_work", secrets_users=bad_cfg, db_path=None
        )
        self.assertFalse(ok)
        self.assertEqual(msg, MISSING_CONFIG_MSG)

    def test_missing_secrets_and_empty_db_handled_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_db = Path(tmp) / "users.db"
            ok, msg, user = authenticate_user(
                "analyst", self.sample_pw, secrets_users={}, env={}, db_path=empty_db
            )
            self.assertFalse(ok)
            self.assertIsNone(user)
            self.assertEqual(msg, MISSING_CONFIG_MSG)

    def test_unauthenticated_access_denied_and_logout_clears_state(self):
        state = {}
        init_auth_state(state)
        self.assertFalse(is_authenticated(state))

        _, _, user = authenticate_user(
            "analyst", self.sample_pw, secrets_users=self.secrets_users, db_path=None
        )
        assert user is not None
        set_authenticated_user(state, user)
        self.assertTrue(is_authenticated(state))
        init_auth_state(state)
        self.assertTrue(is_authenticated(state))

        logout(state)
        self.assertFalse(is_authenticated(state))
        self.assertFalse(state[AUTH_KEY_FLAG])
        for key in (AUTH_KEY_USER, AUTH_KEY_DISPLAY, AUTH_KEY_TIME):
            self.assertNotIn(key, state)
        self.assertEqual(len(AUTH_STATE_KEYS), 4)

    # --- SQLite Sign Up / Registration Validation Tests ---
    def test_registration_validation_rules(self):
        # Empty fields
        self.assertFalse(validate_registration("", "a@b.com", self.sample_pw, self.sample_pw)[0])
        self.assertFalse(validate_registration("Alex", "", self.sample_pw, self.sample_pw)[0])
        # Invalid email formats
        for bad_email in ("notanemail", "a@b", "@domain.com", "a b@c.com"):
            ok, _ = validate_registration("Alex", bad_email, self.sample_pw, self.sample_pw)
            self.assertFalse(ok, f"Should reject email: {bad_email}")
        # Weak passwords
        for weak in ("Short1!", "alllowercase1!", "ALLUPPERCASE1!", "NoNumbersHere!", "NoSpecialChar1"):
            ok, _ = validate_registration("Alex", "alex@example.com", weak, weak)
            self.assertFalse(ok, f"Should reject weak password: {weak}")
        # Mismatch
        ok, msg = validate_registration("Alex", "alex@example.com", self.sample_pw, "Different!123")
        self.assertFalse(ok)
        self.assertIn("match", msg.lower())

    def test_sqlite_registration_duplicate_rejection_and_login(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "users.db"
            ok, msg, rec = register_user(
                "Priya Sharma", "Priya@Example.com", self.sample_pw, self.sample_pw, db_path=db
            )
            self.assertTrue(ok, msg)
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec.username, "priya@example.com")
            self.assertEqual(rec.display_name, "Priya Sharma")

            # Verify exact SQLite schema & Argon2id hash (never plaintext!)
            with closing(sqlite3.connect(str(db))) as conn:
                cols = [r[1] for r in conn.execute("PRAGMA table_info(users)").fetchall()]
                self.assertEqual(cols, ["user_id", "full_name", "email", "password_hash", "created_at"])
                row = conn.execute("SELECT email, password_hash FROM users").fetchone()
                self.assertEqual(row[0], "priya@example.com")
                self.assertTrue(is_argon2_hash(row[1]))
                self.assertNotIn(self.sample_pw, row[1])

            # Duplicate email rejected (case-insensitive)
            ok_dup, dup_msg, _ = register_user(
                "Another Name", "PRIYA@example.com", self.sample_pw, self.sample_pw, db_path=db
            )
            self.assertFalse(ok_dup)
            self.assertIn("already exists", dup_msg.lower())

            # Registered user can log in with email + password
            ok_login, _, logged = authenticate_user(
                "priya@example.com", self.sample_pw, secrets_users={}, env={}, db_path=db
            )
            self.assertTrue(ok_login)
            assert logged is not None
            self.assertEqual(logged.display_name, "Priya Sharma")
            self.assertEqual(logged.source, "sqlite")

            # Wrong password rejected with generic message
            ok_bad, bad_msg, _ = authenticate_user(
                "priya@example.com", "Wrong!Pass123", secrets_users={}, env={}, db_path=db
            )
            self.assertFalse(ok_bad)
            self.assertEqual(bad_msg, GENERIC_INVALID_MSG)

            # SQL injection attempt rejected cleanly
            ok_sqli, sqli_msg, _ = authenticate_user(
                "' OR '1'='1", "anything", secrets_users={}, env={}, db_path=db
            )
            self.assertFalse(ok_sqli)
            self.assertEqual(sqli_msg, GENERIC_INVALID_MSG)

            # Existing admin account continues working alongside SQLite users!
            ok_adm, _, adm_user = authenticate_user(
                "analyst", self.sample_pw, secrets_users=self.secrets_users, env={}, db_path=db
            )
            self.assertTrue(ok_adm)
            assert adm_user is not None
            self.assertEqual(adm_user.source, "config")

    # --- End-to-End Streamlit AppTest: Sign Up -> Login -> Rerun -> Sign Out ---
    def test_app_signup_login_rerun_and_logout_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp_db = Path(tmp) / "users.db"
            init_user_db(temp_db)
            with patch("auth.DEFAULT_USERS_DB_PATH", temp_db), patch(
                "dashboard.login.register_user",
                side_effect=lambda fn, em, pw, cpw: register_user(fn, em, pw, cpw, db_path=temp_db),
            ), patch(
                "dashboard.login.authenticate_user",
                side_effect=lambda u, p: authenticate_user(u, p, db_path=temp_db),
            ), patch(
                "dashboard.login.has_registered_users",
                side_effect=lambda: has_registered_users(temp_db),
            ):
                # 1. Starts on Login page with dashboard hidden
                at = AppTest.from_file(APP_PATH, default_timeout=30)
                at.run()
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
                self.assertEqual(len(at.sidebar.radio), 0)

                # 2. Switch to Sign Up
                goto_signup = [b for b in at.button if b.key == "ciq_goto_signup"][0]
                goto_signup.click().run()
                self.assertEqual(at.session_state["ciq_auth_mode"], "signup")

                # 3. Submit valid registration -> redirects to Login
                at.text_input(key="ciq_signup_name").set_value("Jordan Lee")
                at.text_input(key="ciq_signup_email").set_value("jordan@contextiq.io")
                at.text_input(key="ciq_signup_password").set_value(self.sample_pw)
                at.text_input(key="ciq_signup_confirm").set_value(self.sample_pw)
                [b for b in at.button if b.key == "ciq_signup_submit"][0].click().run()
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
                self.assertEqual(at.session_state["ciq_auth_mode"], "login")
                self.assertEqual(at.session_state["ciq_login_username"], "jordan@contextiq.io")

                # 4. Log in with newly registered account -> unlocks all 6 sections
                at.text_input(key="ciq_login_password").set_value(self.sample_pw)
                [b for b in at.button if b.key == "ciq_login_submit"][0].click().run()
                self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
                self.assertTrue(at.session_state[AUTH_KEY_FLAG])
                self.assertEqual(at.session_state[AUTH_KEY_DISPLAY], "Jordan Lee")
                self.assertEqual(len(at.sidebar.radio), 1)
                self.assertEqual(len(at.sidebar.radio[0].options), 6)

                # 5. Navigate (rerun) -> stays signed in
                at.sidebar.radio[0].set_value("⬡   Recommendations").run()
                self.assertTrue(at.session_state[AUTH_KEY_FLAG])

                # 6. Sign Out -> returns to Login & hides sidebar
                [b for b in at.sidebar.button if b.key == "ciq_sign_out_btn"][0].click().run()
                self.assertFalse(at.session_state[AUTH_KEY_FLAG])
                self.assertEqual(len(at.sidebar.radio), 0)

    def test_existing_admin_login_via_env_in_app(self):
        env_patch = {ENV_USERNAME: "admin", ENV_PASSWORD_HASH: self.sample_hash}
        with patch.dict(os.environ, env_patch, clear=False):
            at = AppTest.from_file(APP_PATH, default_timeout=30)
            at.run()
            at.text_input(key="ciq_login_username").set_value("admin")
            at.text_input(key="ciq_login_password").set_value(self.sample_pw)
            [b for b in at.button if b.key == "ciq_login_submit"][0].click().run()
            self.assertEqual(len(at.exception), 0, [str(e.value) for e in at.exception])
            self.assertTrue(at.session_state[AUTH_KEY_FLAG])
            self.assertEqual(len(at.sidebar.radio), 1)


if __name__ == "__main__":
    unittest.main()
