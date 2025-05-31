import streamlit as st
st.set_page_config(page_title="Fraud Shield", layout="centered")

import pandas as pd
import json
from datetime import datetime
import os
import requests

from rule_engine import load_rules, evaluate_rules
from data_set import *  # patient_ids, provider_ids, locations, diagnoses, services
from historical_data_generator import generate_dataset

# --- App Setup ---
API_URL = "http://3.95.38.215:8000/predict"
output_dir = "fraud_detection_result"
os.makedirs(output_dir, exist_ok=True)

rules = load_rules()
history_df = generate_dataset(num_clean=50, dhour=24, general=True)

# --- Custom CSS ---
def local_css(css):
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

custom_css = """
body {
    background-color: #000000;
    color: white;
}

button[kind="primary"] {
    background-color: #FF0000 !important;
    color: white !important;
}
.stDownloadButton {
    color: white;
}
button {
    color: black !important;
}

div[data-testid="column"] button {
    width: 100%;
    margin-bottom: 0;
}
"""
local_css(custom_css)

# --- Evaluation Logic ---
def evaluate_full_pipeline(row):
    score, alerts = evaluate_rules(row, history_df, rules)

    result = row.copy()
    result["fraud_score"] = score
    result["fraud_alerts"] = alerts
    return result

# --- Initialize Page State ---
if "page" not in st.session_state:
    st.session_state.page = "home"

# --- Always-Visible Navigation ---
nav1, nav2, nav3, nav4 = st.columns(4)
with nav1:
    if st.button("🏠 Home"):
        st.session_state.page = "home"
        st.rerun()
with nav2:
    if st.button("💻 Try Demo"):
        st.session_state.page = "demo"
        st.rerun()
with nav3:
    if st.button("❓ FAQ"):
        st.session_state.page = "faq"
        st.rerun()
with nav4:
    if st.button("📞 Contact"):
        st.session_state.page = "contact"
        st.rerun()

# --- Page Routing ---
if st.session_state.page == "home":
    st.image("Shield.png")
    st.markdown(
        "<p style='text-align: center; font-style: italic; color: white;'>"
        "Catch fraud before it becomes a claim</p>",
        unsafe_allow_html=True
    )
    st.header("Welcome to Fraud Shield")
    st.write("""
    This PoC represents Tier 1 RBA logic only. Advanced fraud detection patterns and integrations (biometric, timestamp chaining, Tier 2) are part of protected IP not included in this demo.
    
    When installed, the Fraud engine's fraud analysis is to be used to cross reference billing claims which are submitted later. 
    
    A simple script
    
    def check_claim_against_dataset(claim_id, dataset_registry):
    
        # Matches a submitted claim against previously recorded real-time dataset using dataset_id.
        # Returns stored fraud score and rules if found.
        
        if claim_id in dataset_registry:
            return dataset_registry[claim_id] # return fraud score, rules, timestamp, etc.
        else:
            return {"error": "Claim not found in real-time dataset. FD system was not active at time of service."}
    """)

elif st.session_state.page == "demo":
    st.header("Healthcare Fraud Detection Demo")
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    with st.form("claim_form"):
        patient_id = st.selectbox("Patient ID", patient_ids)
        provider_id = st.selectbox("Provider ID", provider_ids)
        st.text_input("Date", value=date_str, disabled=True)          # Display current date (readonly)
        st.text_input("Time", value=time_str, disabled=True)          # Display current time (readonly)
        location = st.selectbox("Location", locations)
        diagnosis = st.selectbox("Diagnosis", diagnoses)
        service = st.selectbox("Type of Service", services)
        submitted = st.form_submit_button("Submit a Sample Claim")

    if submitted:

        claim = {
            "Patient ID": patient_id,
            "Provider ID": provider_id,
            "Date": date_str,
            "Time": time_str,
            "Location": location,
            "Diagnosis": diagnosis,
            "Type of service": service,
        }

        # Rule Evaluation
        rule_result = evaluate_full_pipeline(claim)


        # Display Results
        col1, = st.columns(1)

        with col1:
            st.subheader("📋 Rule Engine")
            score = rule_result["fraud_score"]
            if float(score) == 0:
                score = "Claim Score: 0.0 — No Risk (Green Zone)"
                color = "green"
            elif score < 0.5:
                score = f"Claim Score: {score:.2f} — Risk (Yellow Zone)"
                color = "yellow"
            else:
                score = f"Claim Score: {score:.2f} — High Risk (Red Zone)"
                color = "red"
                
            custom_metric_html = f"""
            <div style="padding: 1rem; border: 1px solid #ccc; border-radius: 10px; text-align: center; background-color: {color};">
                <div style="font-size: 16px; font-weight: bold; color: black;">{score}</div>
            </div>
            """
            
            st.markdown(custom_metric_html, unsafe_allow_html=True)                
            
            if rule_result["fraud_alerts"]:
                st.write("🚩 **Alerts:**")
                for alert in rule_result["fraud_alerts"]:
                    st.write(f"- {alert}")
            else:
                st.success("✅ No fraud detected by rules.")

        
        # Save Results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        combined_result = rule_result.copy()

        combined_result["fraud_score"] = round(float(combined_result["fraud_score"]), 2)
        combined_result["fraud_alerts"] = "; ".join(combined_result["fraud_alerts"])
        result_df = pd.DataFrame([combined_result])

        json_path = os.path.join(output_dir, f"fraud_result_{timestamp}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(combined_result, f, indent=4)

        with open(json_path, "rb") as f:
            st.download_button("Download Result as JSON", data=f, file_name="fraud_result.json", mime="application/json")

        csv_path = os.path.join(output_dir, "fraud_results.csv")
        result_df.to_csv(csv_path, mode='a', index=False, header=not os.path.exists(csv_path), encoding="utf-8")

        st.success("✅ Results saved as fraud_results.csv in fraud_detection_result folder.")

elif st.session_state.page == "faq":
    st.header("Frequently Asked Questions")

elif st.session_state.page == "contact":
    st.header("Contact Us")
    st.markdown("""
    📧 **Email:**  
    📞 **Phone:**  
    🌐 **Website:**   
    """)

