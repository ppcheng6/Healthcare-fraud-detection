# auth.py
import streamlit as st
import sqlite3
import bcrypt
from backend.storage_sqlite import DB_PATH

# 🔐 Fetch and validate password securely
def check_password(username: str, password: str) -> bool:
    """
    Verifies a user's password against the stored hashed password in the SQLite database.
    
    Args:
        username (str): The username to validate.
        password (str): The plaintext password entered by the user.
    
    Returns:
        bool: True if the password matches the stored hash, False otherwise.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT password_hash FROM users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()

    if row:
        stored_hash = row[0]
        return bcrypt.checkpw(password.encode(), stored_hash)
    return False

# 🔒 Enforce login using Streamlit session state
def require_login():
    """
    Enforces user authentication using Streamlit session state.
    
    - Displays a login form if the user is not authenticated.
    - Validates credentials via `check_password()`.
    - Sets session state variables (`authenticated`, `username`) upon successful login.
    - Prevents access to the main app until login is complete.
    """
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
        st.stop()

# 👤 Show logged-in user info
def show_user_info():
    """
    Displays the currently authenticated user's username in the sidebar of the Streamlit app.
    """
    st.sidebar.markdown(f"👤 Logged in as: **{st.session_state.get('username', '')}**")
