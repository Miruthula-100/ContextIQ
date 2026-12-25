"""
login.py — Premium ContextIQ Login & Sign Up Interface (Streamlit).

Supports smooth switching between:
  - Login  (registered SQLite email users + configured administrator accounts)
  - Sign Up (public user registration stored in SQLite with Argon2id hashing)

Hides the sidebar completely while unauthenticated so visitors never see
dashboard navigation or data.
"""

from __future__ import annotations

from html import escape
import streamlit as st

from auth import (
    GENERIC_INVALID_MSG,
    authenticate_user,
    has_registered_users,
    load_configured_users,
    register_user,
    set_authenticated_user,
)


LOGIN_LOGO_SVG = """
<svg width="52" height="52" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="ContextIQ logo">
  <defs>
    <linearGradient id="ciqLoginGrad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#3B82F6"/>
      <stop offset="100%" stop-color="#8B5CF6"/>
    </linearGradient>
  </defs>
  <rect width="40" height="40" rx="11" fill="url(#ciqLoginGrad)"/>
  <circle cx="20" cy="20" r="10.5" stroke="white" stroke-width="2.0" stroke-opacity="0.94"/>
  <circle cx="20" cy="20" r="4.6" stroke="white" stroke-width="1.9"/>
  <line x1="20" y1="6.5" x2="20" y2="11.5" stroke="white" stroke-width="1.9" stroke-linecap="round"/>
  <line x1="20" y1="28.5" x2="20" y2="33.5" stroke="white" stroke-width="1.9" stroke-linecap="round"/>
  <line x1="6.5" y1="20" x2="11.5" y2="20" stroke="white" stroke-width="1.9" stroke-linecap="round"/>
  <line x1="28.5" y1="20" x2="33.5" y2="20" stroke="white" stroke-width="1.9" stroke-linecap="round"/>
  <circle cx="28.5" cy="11.5" r="2.6" fill="#E0E7FF"/>
</svg>
"""


def _inject_login_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }

        /* Deep navy & purple SaaS login backdrop */
        .stApp {
            background:
                radial-gradient(circle at 18% 20%, rgba(59, 130, 246, 0.24) 0%, rgba(11, 18, 32, 0) 42%),
                radial-gradient(circle at 82% 78%, rgba(124, 58, 237, 0.28) 0%, rgba(11, 18, 32, 0) 45%),
                linear-gradient(135deg, #070D19 0%, #0F172A 48%, #1E1B4B 100%);
            color: #F8FAFC;
        }

        /* Hide sidebar & header toggle while unauthenticated */
        section[data-testid="stSidebar"],
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapseButton"],
        [data-testid="collapsedControl"],
        header[data-testid="stHeader"],
        footer {
            display: none !important;
        }

        .block-container {
            padding-top: 4.0vh !important;
            padding-bottom: 3rem !important;
            max-width: 1100px;
        }

        /* Centered glass auth card */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(15, 23, 42, 0.86) !important;
            backdrop-filter: blur(16px);
            border: 1px solid rgba(148, 163, 184, 0.22) !important;
            border-radius: 18px !important;
            padding: 1.9rem 2.1rem 1.65rem 2.1rem !important;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(124, 58, 237, 0.10) !important;
        }

        .ciq-login-brand {
            text-align: center;
            margin-bottom: 1.15rem;
        }
        .ciq-login-logo {
            display: inline-flex;
            margin-bottom: 0.6rem;
            filter: drop-shadow(0 8px 20px rgba(59, 130, 246, 0.35));
        }
        .ciq-login-title {
            font-size: 1.62rem;
            font-weight: 800;
            color: #FFFFFF;
            letter-spacing: -0.03em;
            line-height: 1.15;
            margin: 0;
        }
        .ciq-login-sub {
            font-size: 0.85rem;
            font-weight: 500;
            color: #CBD5E1;
            margin: 0.25rem 0 0 0;
        }
        .ciq-login-tagline {
            font-size: 0.76rem;
            font-style: italic;
            color: #93C5FD;
            margin: 0.20rem 0 0 0;
        }
        .ciq-auth-mode-label {
            text-align: center;
            font-size: 0.94rem;
            font-weight: 700;
            color: #E2E8F0;
            margin: 0.15rem 0 0.75rem 0;
            letter-spacing: -0.01em;
        }
        .ciq-login-divider {
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(148,163,184,0.28), transparent);
            margin: 0.95rem 0 0.95rem 0;
        }

        /* Form labels & dark glass inputs */
        div[data-testid="stVerticalBlockBorderWrapper"] label p {
            color: #E2E8F0 !important;
            font-size: 0.81rem !important;
            font-weight: 600 !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] input[type="text"],
        div[data-testid="stVerticalBlockBorderWrapper"] input[type="password"] {
            background-color: rgba(30, 41, 59, 0.90) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(148, 163, 184, 0.28) !important;
            border-radius: 10px !important;
            padding: 0.58rem 0.85rem !important;
            font-size: 0.90rem !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] input:focus {
            border-color: #7C3AED !important;
            box-shadow: 0 0 0 3px rgba(124, 58, 237, 0.25) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] input::placeholder {
            color: #64748B !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] div[data-baseweb="input"] button {
            color: #CBD5E1 !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] div[data-baseweb="input"] {
            background-color: rgba(30, 41, 59, 0.90) !important;
            border-radius: 10px !important;
        }

        /* Primary CTA button (Sign In / Create Account) */
        div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #2563EB 0%, #7C3AED 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.62rem 1rem !important;
            font-size: 0.92rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.01em;
            box-shadow: 0 8px 22px rgba(37, 99, 235, 0.30) !important;
            transition: transform 0.14s ease, box-shadow 0.14s ease, filter 0.14s ease !important;
            margin-top: 0.30rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="primary"]:hover {
            filter: brightness(1.08);
            transform: translateY(-1px);
            box-shadow: 0 10px 26px rgba(124, 58, 237, 0.38) !important;
        }

        /* Secondary link-style mode switch button */
        div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"] {
            background: transparent !important;
            color: #93C5FD !important;
            border: 1px solid rgba(147, 197, 253, 0.25) !important;
            border-radius: 9px !important;
            padding: 0.44rem 0.75rem !important;
            font-size: 0.81rem !important;
            font-weight: 600 !important;
            margin-top: 0.35rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] .stButton > button[kind="secondary"]:hover {
            background: rgba(59, 130, 246, 0.14) !important;
            color: #FFFFFF !important;
            border-color: #60A5FA !important;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stCheckbox"] p {
            color: #94A3B8 !important;
            font-size: 0.78rem !important;
            font-weight: 500 !important;
        }

        .ciq-pw-hint {
            color: #94A3B8;
            font-size: 0.71rem;
            margin: -0.25rem 0 0.45rem 0.05rem;
            line-height: 1.4;
        }
        .ciq-login-err {
            background: rgba(220, 38, 38, 0.16);
            border: 1px solid rgba(248, 113, 113, 0.40);
            border-radius: 10px;
            color: #FECACA;
            font-size: 0.80rem;
            padding: 0.60rem 0.82rem;
            margin-top: 0.70rem;
        }
        .ciq-login-ok {
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(52, 211, 153, 0.42);
            border-radius: 10px;
            color: #A7F3D0;
            font-size: 0.80rem;
            padding: 0.62rem 0.82rem;
            margin-bottom: 0.80rem;
        }
        .ciq-login-info {
            background: rgba(59, 130, 246, 0.14);
            border: 1px solid rgba(96, 165, 250, 0.35);
            border-radius: 10px;
            color: #BFDBFE;
            font-size: 0.77rem;
            padding: 0.56rem 0.80rem;
            margin-bottom: 0.75rem;
        }
        .ciq-login-foot {
            text-align: center;
            color: #64748B;
            font-size: 0.71rem;
            margin-top: 0.95rem;
            line-height: 1.5;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_brand_header() -> None:
    st.markdown(
        f"""
        <div class="ciq-login-brand">
          <div class="ciq-login-logo">{LOGIN_LOGO_SVG}</div>
          <div class="ciq-login-title">ContextIQ</div>
          <div class="ciq-login-sub">AI-Powered Advertising Intelligence &amp; Targeting Optimization</div>
          <div class="ciq-login-tagline">Turning Web Context into Smarter Advertising Decisions.</div>
        </div>
        <div class="ciq-login-divider"></div>
        """,
        unsafe_allow_html=True,
    )


def _render_login_form() -> None:
    st.markdown('<div class="ciq-auth-mode-label">Sign in to your account</div>', unsafe_allow_html=True)

    success_msg = st.session_state.pop("ciq_signup_success", "")
    if success_msg:
        st.markdown(
            f'<div class="ciq-login-ok" role="status">{escape(str(success_msg))}</div>',
            unsafe_allow_html=True,
        )

    if not load_configured_users() and not has_registered_users():
        st.markdown(
            '<div class="ciq-login-info">New here? Click <strong>Sign Up</strong> below to create your account, '
            'or configure an administrator account in <code>.streamlit/secrets.toml</code>.</div>',
            unsafe_allow_html=True,
        )

    username = st.text_input(
        "Email or username",
        placeholder="you@company.com or username",
        key="ciq_login_username",
        autocomplete="username",
    )
    show_pw = st.checkbox("Show password", value=False, key="ciq_login_show_pw")
    password = st.text_input(
        "Password",
        type="default" if show_pw else "password",
        placeholder="Enter your password",
        key="ciq_login_password",
        autocomplete="current-password",
    )

    if st.button("Sign In to ContextIQ", type="primary", width="stretch", key="ciq_login_submit"):
        with st.spinner("Verifying credentials..."):
            ok, msg, user = authenticate_user(username, password)
        if ok and user is not None:
            st.session_state.pop("ciq_login_password", None)
            st.session_state.pop("ciq_login_error", None)
            set_authenticated_user(st.session_state, user)
            st.rerun()
        else:
            st.session_state["ciq_login_error"] = msg or GENERIC_INVALID_MSG

    err_msg = st.session_state.get("ciq_login_error", "")
    if err_msg:
        st.markdown(
            f'<div class="ciq-login-err" role="alert">{escape(str(err_msg))}</div>',
            unsafe_allow_html=True,
        )

    if st.button("Don't have an account? Sign Up", type="secondary", width="stretch", key="ciq_goto_signup"):
        st.session_state["ciq_auth_mode"] = "signup"
        st.session_state.pop("ciq_login_error", None)
        st.session_state.pop("ciq_signup_error", None)
        st.rerun()


def _render_signup_form() -> None:
    st.markdown('<div class="ciq-auth-mode-label">Create your ContextIQ account</div>', unsafe_allow_html=True)

    full_name = st.text_input(
        "Full name",
        placeholder="Alex Morgan",
        key="ciq_signup_name",
        autocomplete="name",
    )
    email = st.text_input(
        "Email address",
        placeholder="you@company.com",
        key="ciq_signup_email",
        autocomplete="email",
    )
    show_pw = st.checkbox("Show passwords", value=False, key="ciq_signup_show_pw")
    pw_type = "default" if show_pw else "password"
    password = st.text_input(
        "Password",
        type=pw_type,
        placeholder="Create a strong password",
        key="ciq_signup_password",
        autocomplete="new-password",
    )
    st.markdown(
        '<div class="ciq-pw-hint">Must be 8+ characters with uppercase, lowercase, number, and special character.</div>',
        unsafe_allow_html=True,
    )
    confirm_password = st.text_input(
        "Confirm password",
        type=pw_type,
        placeholder="Re-enter your password",
        key="ciq_signup_confirm",
        autocomplete="new-password",
    )

    if st.button("Create Account", type="primary", width="stretch", key="ciq_signup_submit"):
        with st.spinner("Creating your account..."):
            ok, msg, record = register_user(full_name, email, password, confirm_password)
        if ok and record is not None:
            # Clear transient registration inputs & redirect cleanly to Login
            for k in ("ciq_signup_name", "ciq_signup_email", "ciq_signup_password", "ciq_signup_confirm", "ciq_signup_error", "ciq_login_error"):
                st.session_state.pop(k, None)
            st.session_state["ciq_login_username"] = record.username
            st.session_state["ciq_signup_success"] = msg
            st.session_state["ciq_auth_mode"] = "login"
            st.rerun()
        else:
            st.session_state["ciq_signup_error"] = msg

    err_msg = st.session_state.get("ciq_signup_error", "")
    if err_msg:
        st.markdown(
            f'<div class="ciq-login-err" role="alert">{escape(str(err_msg))}</div>',
            unsafe_allow_html=True,
        )

    if st.button("Already have an account? Login", type="secondary", width="stretch", key="ciq_goto_login"):
        st.session_state["ciq_auth_mode"] = "login"
        st.session_state.pop("ciq_signup_error", None)
        st.session_state.pop("ciq_login_error", None)
        st.rerun()


def render_login_page() -> None:
    """Render the centered ContextIQ Login / Sign Up screen."""
    _inject_login_css()
    if "ciq_auth_mode" not in st.session_state:
        st.session_state["ciq_auth_mode"] = "login"

    _, center, _ = st.columns([1.05, 1.45, 1.05])
    with center:
        with st.container(border=True):
            _render_brand_header()
            if st.session_state["ciq_auth_mode"] == "signup":
                _render_signup_form()
            else:
                _render_login_form()

            st.markdown(
                '<div class="ciq-login-foot">'
                'Protected by Argon2id password hashing &amp; SQLite parameterized queries.<br/>'
                'Local internship demonstration.'
                '</div>',
                unsafe_allow_html=True,
            )
