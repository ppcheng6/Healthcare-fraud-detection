# auth.py
import streamlit as st
import hashlib


# -------------------------------------------------
#  credentials
# -------------------------------------------------
USER_CREDENTIALS = {
    "admin": hashlib.sha256("pass".encode()).hexdigest(),
    "auditor": hashlib.sha256("audit123".encode()).hexdigest(),
}


# -------------------------------------------------
# Secure password check
# -------------------------------------------------
def check_password(username: str, password: str) -> bool:
    pw_hash = hashlib.sha256(password.encode()).hexdigest()
    return USER_CREDENTIALS.get(username) == pw_hash


# -------------------------------------------------
#  Reusable login block
# -------------------------------------------------
def require_login():
    """Call this at the top of page that needs auth"""
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "username" not in st.session_state:
        st.session_state.username = ""

    if not st.session_state.authenticated:
        st.title("🔒 Login Required")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            if check_password(username, password):
                st.session_state.authenticated = True
                st.session_state.username = username
                st.success(f"✅ Welcome, {username}!")
                st.rerun()
            else:
                st.error("❌ Invalid credentials.")
        st.stop()  # 🚫 Block the rest of the page


# -------------------------------------------------
# Logout function
# -------------------------------------------------
def logout():
    st.session_state.authenticated = False
    st.session_state.username = ""
    st.success("🔒 You have been logged out.")
    st.rerun()


# -------------------------------------------------
# ✅ Optional: Display who is logged in
# -------------------------------------------------
def show_user_info():
    if st.session_state.get("authenticated"):
        st.sidebar.markdown(f"👤 Logged in as: **{st.session_state.username}**")
        if st.sidebar.button("🔓 Logout"):
            logout()
