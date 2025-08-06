import streamlit as st

def render():
    """
    Renders the home page for the Fraud Shield application.
    Displays branding, key features, and navigation guidance.
    """

    st.title("🛡️ Welcome to Fraud Shield")

    # === Load Image Safely ===
    try:
        st.image("Shield.png", use_column_width=True)
    except FileNotFoundError:
        st.warning("⚠️ Shield image not found. Please check if 'Shield.png' exists.")

    # === Feature List ===
    st.markdown("""
    - 🕵️‍♂️ **Detect fraud, waste, and abuse in real-time**
    - 🤖 **Combine AI fraud and anomaly detection with rule-based insights**
    - 🔍 **Drill down into suspicious data with full transparency**
    - 🔒 **Role-Based Access: CP, Mid-Level, and Expert dashboards**
    - 🗂️ **Track actions and audits securely**
    - 📊 **Use the sidebar to navigate between sections in dashboards**
    """)
