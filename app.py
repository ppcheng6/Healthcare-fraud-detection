# app.py
import streamlit as st
from app_pages import home, try_demo, provider_view, dashboard

st.set_page_config(page_title="Fraud Shield", layout="wide")
st.sidebar.title("🛡️ Fraud Shield Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "💻 Try Demo", "📊 Dashboard", "🔍 Provider View",
                                 "❓ FAQ", "📬 Contact"])

if page == "🏠 Home":
    home.render()
    
elif page == "💻 Try Demo":
    provider_id = try_demo.render()
    st.session_state.provider_id = provider_id
    
elif page == "📊 Dashboard":
    dashboard.render()

elif page == "🔍 Provider View":
    provider_id = st.session_state.provider_id
    provider_view.render(provider_id)

elif page == "❓ FAQ":
    st.header("Frequently Asked Questions")
    st.write("""
    - **What does the fraud score mean?**  
      It's a risk score based on rule-based analysis of the submitted claim dataset.
    """)
    
elif page == "📬 Contact":
    st.header("Contact Us")
    st.markdown("""
    📧 **Email:**   
    📞 **Phone:**  
    🌐 **Website:**   
    """)