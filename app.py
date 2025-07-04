# app.py
import streamlit as st
from app_pages import home, try_demo, provider_view, dashboard
import hashlib
from auth import require_login, show_user_info
from load_historical_data import load
import warnings
warnings.filterwarnings("ignore")

require_login()
history_df = load()

# Page config
st.set_page_config(
    page_title="Fraud Shield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

with open("styles.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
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


# Sidebar Navigation only shown when logged in
st.sidebar.title("🛡️ Fraud Shield Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Home",
        "💻 Try Demo",
        "📊 Dashboard",
        "🔍 Provider View",
        "❓ FAQ",
        "📬 Contact"
    ]
)

# Route pages
if page == "🏠 Home":
    home.render()

elif page == "💻 Try Demo":
    
    provider_id = try_demo.render(history_df)
    if provider_id:
        st.session_state["provider_id"] = provider_id
        
elif page == "📊 Dashboard":
    dashboard.render(history_df)

elif page == "🔍 Provider View":
    provider_id = st.session_state.get("provider_id", None)
    if provider_id is None:
        st.warning("⚠️ No provider selected yet. Please run the demo first.")
    else:
        provider_view.render(provider_id, history_df)

elif page == "❓ FAQ":
    st.header("❓ Frequently Asked Questions")
    st.write("""
        **What does the fraud score mean?**  
        The fraud score is a risk estimate calculated from rule-based and AI-based signals.
        
        **How do I use the app?**  
        Use the sidebar to navigate between the overview dashboard, claim demo, and provider views.
    """)

elif page == "📬 Contact":
    st.header("📬 Contact Us")
    st.markdown("""
        - 📧 **Email:** 
        - 📞 **Phone:**   
        - 🌐 **Website:** 
    """)
