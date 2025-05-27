import streamlit as st
import pandas as pd
import json
from datetime import datetime
import os
import requests

from rule_engine import load_rules, evaluate_rules
from tier2_comparator import run_tier2_checks
from data_set import *  # patient_ids, provider_ids, locations, diagnoses, services
from historical_data_generator import generate_dataset

# --- Config ---
API_URL = "http://3.95.38.215:8000/predict"  # Make sure FastAPI is running here
output_dir = "fraud_detection_result"
os.makedirs(output_dir, exist_ok=True)

# Load fraud rules
rules = load_rules()
history_df = generate_dataset(num_clean=50, dhour=24, general=True)

# --- Tier 1 and Tier 2 Logic ---
def evaluate_full_pipeline(row):
    tier1_score, tier1_alerts = evaluate_rules(row, history_df, rules)
    tier2_alerts = run_tier2_checks(row, history_df) if tier1_score == "Green" else []
    alerts = tier1_alerts + tier2_alerts
    result = row.copy()
    result["fraud_score"] = tier1_score
    result["fraud_alerts"] = alerts
    return result

# --- Streamlit UI ---
st.set_page_config(page_title="Healthcare Fraud Detection", layout="centered")
st.title("Healthcare Fraud Detection POC")
st.markdown("Submit a synthetic claim to run Tier 1, Tier 2, and AI model-based fraud evaluation.")

now = datetime.now()
date_str = now.strftime("%Y-%m-%d")
time_str = now.strftime("%H:%M:%S")

with st.form("claim_form"):
    patient_id = st.selectbox("Patient ID", patient_ids)
    provider_id = st.selectbox("Provider ID", provider_ids)
    st.text_input("Date", value=date_str, disabled=True)
    st.text_input("Time", value=time_str, disabled=True)
    location = st.selectbox("Location", locations)
    diagnosis = st.selectbox("Diagnosis", diagnoses)
    service = st.selectbox("Type of Service", services)
    submitted = st.form_submit_button("Submit Claim")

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

    # === Rule Engine Evaluation ===
    rule_result = evaluate_full_pipeline(claim)

    # === AI Model Prediction via FastAPI ===
    try:
        api_payload = {
            "provider_id": provider_id,
            "patient_id": patient_id,
            "location": location,
            "diagnosis": diagnosis,
            "service": service
        }

        response = requests.post(API_URL, json=api_payload)
        if response.status_code == 200:
            ai_result = response.json()
        else:
            ai_result = {"label": "N/A", "score_distribution": {}, "error": f"API error: {response.status_code}"}
    except Exception as e:
        ai_result = {"label": "N/A", "score_distribution": {}, "error": f"Request failed: {str(e)}"}

    # === Display Results ===
    st.subheader("📋 Fraud Evaluation Results")

    # Rule-based score
    st.metric("Rule-Based Score", rule_result["fraud_score"])
    if rule_result["fraud_alerts"]:
        st.write("🚩 **Rule-Based Alerts**")
        for alert in rule_result["fraud_alerts"]:
            st.write(f"- {alert}")
    else:
        st.success("✅ No fraud detected by rules.")

    # AI Model score
    st.metric("AI Model Prediction", ai_result.get("label", "N/A"))
    st.write("📊 **Model Score Distribution**")
    st.json(ai_result.get("score_distribution", {}))
    if ai_result.get("error"):
        st.warning(f"⚠️ Model API error: {ai_result['error']}")

    # === Save Results ===
    combined_result = rule_result.copy()
    combined_result["ai_label"] = ai_result.get("label", "N/A")
    combined_result["ai_score_distribution"] = ai_result.get("score_distribution", {})
    combined_result["ai_error"] = ai_result.get("error", "")

    # Convert alerts for storage
    combined_result["fraud_alerts"] = "; ".join(combined_result["fraud_alerts"])
    result_df = pd.DataFrame([combined_result])

    # Save to JSON
    json_path = os.path.join(output_dir, "fraud_result.json")
    with open(json_path, "w") as f:
        json.dump(combined_result, f, indent=4)

    with open(json_path, "rb") as f:
        st.download_button("Download Result as JSON", data=f, file_name="fraud_result.json", mime="application/json")

    # Save to CSV
    csv_path = os.path.join(output_dir, "fraud_results.csv")
    result_df.to_csv(csv_path, mode='a', index=False, header=not os.path.exists(csv_path))

    st.success("✅ Results saved.")
