import streamlit as st
st.set_page_config(page_title="Fraud Shield", layout="centered")

import pandas as pd
import json
from datetime import datetime, timedelta
import os
from pathlib import Path
import random

from rule_engine import load_rules, evaluate_rules, load_waste_abuse_rules, evaluate_waste_abuse
from data_set import *  # patient_ids, provider_ids, locations, diagnoses, order_data
from historical_data_generator import generate_dataset
from ai_model import *

# --- App Setup ---
output_dir = "fraud_detection_result"
os.makedirs(output_dir, exist_ok=True)

rules = load_rules()
history_df = generate_dataset(num_clean=250, dhour=24, general=True)

# --- Custom CSS ---
def local_css(css):
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

custom_css = """
body {
    background-color: #000000;
    color: white;
    font-size: 18px;
}
h1, h2, h3, .stHeader, .stSubheader {
    font-size: 20px !important;
}
.stMarkdown p {
    font-size: 18px !important;
}
div[data-testid="stSelectbox"] label {
    color: black !important;
    font-size: 18px !important;
    font-weight: bold !important;
}
div[data-baseweb="select"] * {
    font-size: 18px !important;
    color: black !important;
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
 
    waste_rules = load_waste_abuse_rules()
    waste_score, abuse_score, waste_alerts, abuse_alerts = evaluate_waste_abuse(row, history_df, waste_rules)

    result["waste_score"] = round(waste_score, 2)
    result["abuse_score"] = abuse_score
    result["waste_alerts"] = waste_alerts
    result["abuse_alerts"] = abuse_alerts
    
    # --- AI  ---
    result['AI_kickback_scheme_fraud_score'] = round(kickback_scheme(history_df, row), 2)
    result['AI_multiple_unnecessary_services_fraud_score'] = round(multiple_unnecessary_services(history_df, row), 2)
    result['AI_unnecessary_lab_fraud_score'] =  round(unnecessary_lab_tests_completed(history_df, row), 2)
    result['AI_up_coding_fraud_score'] = round(up_coding_serverice(history_df, row), 2)
    
    result['AI_waste_score'] = round(waste_detection(history_df, row), 2)
    result['AI_abuse_score'] = round(abuse_detection(history_df, row), 2) 
    
    return result   


# Function to generate a random datetime within the last `dhour` hours (default 24 hours)
def random_datetime_within_last_hours(dhour=24):
    now = datetime.now()
    past_hours = now - timedelta(hours=dhour)
    random_dt = past_hours + timedelta(seconds=random.randint(0, dhour*3600))
    return random_dt

# --- Initialize Page State ---
if "page" not in st.session_state:
    st.session_state.page = "home"

# --- Navigation ---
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
    st.markdown("<p style='text-align: center; font-style: italic; color: white;'>Catch fraud before it becomes a claim</p>", unsafe_allow_html=True)
    st.header("Welcome to Fraud Shield")
    st.write("""
    This PoC represents the enhanced Tier 1 RBA logic and AI detection for fraud, waste and abuse. 
    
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
    st.header("Healthcare Real Time Fraud Detection")
    case_type = st.selectbox("Choose a Case Type", [
        "Order service",
        "General service"
    ])

    with st.form("case_form"):
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M")

        if case_type == "General service":
            
            # Generate a random timestamp within last `dhour` hours
            random_dt = random_datetime_within_last_hours(dhour=5)
            pickup_date =  random_dt.strftime("%Y-%m-%d")   # Format date as string YYYY-MM-DD
            pickup_time =  random_dt.strftime("%H:%M")      # Format time as string HH:MM
            
            with st.container():
                col1, col2 = st.columns(2)
                with col1:
                    default_patient = random.choice(patient_ids)
                    patient_id = st.selectbox("Patient ID", patient_ids, index=patient_ids.index(default_patient))
                    
                    default_provider = random.choice(provider_ids)
                    provider_id = st.selectbox("Provider ID", provider_ids, index=provider_ids.index(default_provider))
                    st.text_input("Time", value=pickup_time, disabled=True)
                    st.text_input("Date", value=pickup_date, disabled=True)
                    
                with col2:
                    # Randomly choose a default location
                    default_location = random.choice(locations)
                    location = st.selectbox("Location", locations, index=locations.index(default_location))
                    diagnosis = st.selectbox("Diagnosis", diagnoses)
                    service = st.selectbox("Service", services)
                  
        elif case_type == "Order service":
                
            col1, col2 = st.columns(2)
        
            with col1:
                patient_id = st.selectbox("Patient ID", patient_ids, key="order_patient_id")
                provider_id = st.selectbox("Provider ID", provider_ids, key="order_provider_id")
                st.text_input("Time", value=time_str, disabled=True, key="order_time")
                st.text_input("Date", value=date_str, disabled=True, key="order_date")
                default_location = random.choice(locations)
                location = st.selectbox("Location", locations, index=locations.index(default_location), key="order_location")
        
            with col2:
                # Diagnosis selectbox
                diagnosis = st.selectbox("Diagnosis", diagnoses, key="order_diagnosis")
        
                # Continue with dynamic UI
                diagnosis_services = diagnosis_service_map.get(diagnosis, [])
                requested_service = st.selectbox("Requested Service", diagnosis_services, key=f"order_requested_service_{diagnosis}")
        
                valid_vendors = list({
                    vendor for item in order_data
                    if item["Order"] == requested_service
                    for vendor in item["Allowed Vendors"]
                })
                selected_vendor = st.selectbox("Vendor Sector", valid_vendors, key=f"order_vendor_{requested_service}")
        
                vendor_services = list({
                    service for item in order_data
                    if item["Order"] == requested_service and selected_vendor in item["Allowed Vendors"]
                    for service in item["Vendor Services"]
                })
                vender_service = st.selectbox("Vendor's Service", vendor_services, key=f"order_vendor_service_{requested_service}_{selected_vendor}")


        submitted = st.form_submit_button("Submit Case")

    if submitted:
        if case_type == "General service":
            claim = {
                "Patient ID": patient_id,
                "Provider ID": provider_id,
                "Date": date_str,
                "Time": time_str,
                "Location": location if 'location' in locals() else "N/A",
                "Diagnosis": diagnosis,
                "Order": "",
                "Type of service": service,
                "Order_service":False
            }
        elif case_type == "Order service":
            claim = {
                "Patient ID": patient_id,
                "Provider ID": provider_id,
                "Date": date_str,
                "Time": time_str,
                "Location": location if 'location' in locals() else "N/A",
                "Diagnosis": diagnosis,
                "Type of service": requested_service,
                "Vendor's service": vender_service,
                "Order_service":True
            }

        result = evaluate_full_pipeline(claim)
        
        # Check for same-day services by same provider
        matched_services = history_df[
            (history_df["Provider ID"] == claim["Provider ID"]) &
            (history_df["Date"] == claim["Date"])
        ]
    
        st.subheader("📆 Other Services by This Provider on Same Date")
        
        if not matched_services.empty:
                
            # Exclude the current claim if needed
            filtered = matched_services.copy()
            filtered = filtered[filtered["Patient ID"] != claim["Patient ID"]]
    
            # Display relevant columns
            st.dataframe(
                filtered[["Patient ID", "Time", "Location", "Diagnosis", "Type of service"]],
                use_container_width=True
            )
            
        else:
            st.info("There is no other service by this provider on the same date.")            
        
        st.subheader("📋 Rule Engine Result")
        score = result["fraud_score"]
        
        waste_score = result["waste_score"]
        abuse_score = result["abuse_score"]
        
        def score_color(score):
            return "green" if score == 0 else "yellow" if score < 0.5 else "red"
        
        st.markdown(f"""
        <div style='background-color:{score_color(score)}; padding:10px; border-radius:8px; text-align:center;'>
            <strong>Fraud Score:</strong> {score:.2f}
        </div>
        <div style='background-color:{score_color(waste_score)}; padding:10px; border-radius:8px; text-align:center; margin-top:10px;'>
            <strong>Waste Score:</strong> {waste_score}
        </div>
        <div style='background-color:{score_color(abuse_score)}; padding:10px; border-radius:8px; text-align:center; margin-top:10px;'>
            <strong>Abuse Score:</strong> {abuse_score}
        </div>
        """, unsafe_allow_html=True)
        
        if result["fraud_alerts"]:
            st.write("🚩 **Fraud Alerts:**")
            for alert in result["fraud_alerts"]:
                st.write(f"- {alert}")
        if result["waste_alerts"]:
            st.write("♻️ **Waste Alerts:**")
            for alert in result["waste_alerts"]:
                st.write(f"- {alert}")
        if result["abuse_alerts"]:
            st.write("🛑 **Abuse Alerts:**")
            for alert in result["abuse_alerts"]:
                st.write(f"- {alert}")
                
        st.markdown("### 🤖 AI Model Scores")
        
        ai_scores = {
            "🧾 Kickback Scheme Fraud": result['AI_kickback_scheme_fraud_score'],
            "🌀 Multiple Unnecessary Services": result['AI_multiple_unnecessary_services_fraud_score'],
            "🔬 Unnecessary Lab Test": result['AI_unnecessary_lab_fraud_score'],
            "📈 Upcoding Service": result['AI_up_coding_fraud_score'],
            "♻️ Waste Detection": result['AI_waste_score'],
            "🚨 Abuse Detection": result['AI_abuse_score']
        }
        
        st.markdown("<ul>", unsafe_allow_html=True)
        for label, score in ai_scores.items():
            st.markdown(f"<li>{label} Score: <strong>+{score:.2f}</strong></li>", unsafe_allow_html=True)
        st.markdown("</ul>", unsafe_allow_html=True)

        result["fraud_alerts"] = "; ".join(result["fraud_alerts"])
        result["waste_alerts"] = "; ".join(result["waste_alerts"])
        result["abuse_alerts"] = "; ".join(result["abuse_alerts"])
        result["Order_service"] =  "Order" if result.get("Order_service") else "General"
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = Path(output_dir) / f"violations_log_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)
        with open(json_path, "rb") as f:
            st.download_button("📥 Download JSON", f, file_name="fraud_result.json")

        csv_path = Path(output_dir) / "violations_logs.csv"
        pd.DataFrame([result]).to_csv(csv_path, mode='a', index=False, header=not csv_path.exists())
        st.success("✅ Saved to violations_log.csv")

elif st.session_state.page == "faq":
    st.header("Frequently Asked Questions")
    st.write("""
    - **What does the fraud score mean?**  
      It's a risk score based on rule-based analysis of the submitted claim dataset.
    """)

elif st.session_state.page == "contact":
    st.header("Contact Us")
    st.markdown("""
    📧 **Email:**   
    📞 **Phone:**  
    🌐 **Website:**   
    """)
