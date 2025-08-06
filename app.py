# app.py

import streamlit as st
from app_pages import home, cp_dashboard, mid_level_dashboard, expert_dashboard
from backend.auth import require_login, show_user_info
from backend.load_historical_data import load, load_dataset
import traceback
import warnings
import os

warnings.filterwarnings("ignore")

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

# Setup login
require_login()

try:
    # Load history only once per session
    if "history_df" not in st.session_state:
        st.session_state["history_df"] = load()
        st.session_state["dataset"] = load_dataset(st.session_state["history_df"])

    history_df = st.session_state["history_df"]
    dataset = st.session_state["dataset"]

except Exception as e:
    error_log = traceback.format_exc()
    with open("logs/app_errors.log", "a") as f:
        f.write(f"\n\n--- Exception during startup ---\n{error_log}")
    st.error("⚠️ Failed to load historical data or dataset.")
    st.exception(e)
    st.stop()

# Page config
st.set_page_config(
    page_title="Fraud Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load CSS
try:
    with open("styles.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    st.warning("⚠️ styles.css not found — default styling applied.")

# Additional custom styles
st.markdown("""
    <style>
    html, body, [class*="css"] {
        font-family: "Segoe UI", sans-serif;
    }
    div[data-testid="stSelectbox"] label,
    div[data-testid="stTextInput"] label {
        font-weight: 800;
        font-size: 1.8em;
        color: #264653;
    }
    span[data-baseweb="select"], input {
        font-size: 1.2em !important;
    }
    div.stButton > button {
        background-color: #2a9d8f;
        color: white;
        padding: 0.75em 2em;
        font-size: 1.3em;
        border-radius: 8px;
        border: none;
        cursor: pointer;
    }
    div.stButton > button:hover {
        background-color: #21867a;
        transition: 0.3s;
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("🛡️ Fraud Shield Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "🗂️ CP Dashboard",
        "🔍 Mid-Level Dashboard",
        "🧠 Higher/Admin Dashboard",
        "❓ FAQ",
        "📬 Contact"
    ]
)

# Route Pages with Error Handling
try:
    if page == "🏠 Home":
        home.render()

    elif page == "🗂️ CP Dashboard":
        cp_dashboard.render(dataset)

    elif page == "🔍 Mid-Level Dashboard":
        mid_level_dashboard.render(dataset, history_df)

    elif page == "🧠 Higher/Admin Dashboard":
        expert_dashboard.render(dataset, history_df)

    elif page == "❓ FAQ":
        st.header("❓ Frequently Asked Questions")

    elif page == "📬 Contact":
        st.header("📬 Contact Us")
        st.markdown("""
            - 📧 **Email:** 
            - 📞 **Phone:** 
            - 🌐 **Website:**  
        """)

except Exception as e:
    st.error(f"An error occurred while rendering **{page}**.")
    st.exception(e)
    with open("logs/app_errors.log", "a") as f:
        f.write(f"\n\n--- Exception during page render ({page}) ---\n{traceback.format_exc()}")
