import streamlit as st
import pandas as pd
import json
from datetime import datetime
from rule_engine import load_rules, evaluate_rules  # Custom rule-based fraud detection functions
from tier2_comparator import run_tier2_checks       # Additional heuristic checks for fraud
import os
from data_set import *  # Must define: patient_ids, provider_ids, locations, diagnoses, services
from historical_data_generator import generate_dataset

# Ensure output directory exists for saving results
output_dir = "fraud_detection_result"
os.makedirs(output_dir, exist_ok=True)

# Load predefined fraud detection rules (Tier 1 rules)
rules = load_rules()

# generate historical claims dataset 
history_df =  generate_dataset(num_clean=50, dhour=24, general=True)

# Main pipeline function to evaluate a single claim record using the loaded rules and heuristics
def evaluate_full_pipeline(row):
    # Evaluate Tier 1 rules, which returns a fraud score and list of alerts
    tier1_score, tier1_alerts = evaluate_rules(row, history_df, rules)
    
    # Run Tier 2 heuristic checks only if Tier 1 score is "Green" (no immediate fraud)
    tier2_alerts = run_tier2_checks(row, history_df) if tier1_score == "Green" else []
    
    # Combine alerts from both tiers
    alerts = tier1_alerts + tier2_alerts
    
    # Copy claim data and add fraud evaluation results
    result = row.copy()
    result["fraud_score"] = tier1_score
    result["fraud_alerts"] = alerts
    return result

# --- Streamlit UI setup starts here ---
st.set_page_config(page_title="Healthcare Fraud Detection", layout="centered")
st.title("Healthcare Fraud Detection POC")
st.markdown("Submit a synthetic claim to run Tier 1, Tier 2, and optional AI checks.")

# Get current date and time to pre-fill form fields
now = datetime.now()
date_str = now.strftime("%Y-%m-%d")
time_str = now.strftime("%H:%M:%S")

# Form for user to input synthetic claim data
with st.form("claim_form"):
    patient_id = st.selectbox("Patient ID", patient_ids)          # Select patient from predefined list
    provider_id = st.selectbox("Provider ID", provider_ids)       # Select provider from predefined list
    st.text_input("Date", value=date_str, disabled=True)          # Display current date (readonly)
    st.text_input("Time", value=time_str, disabled=True)          # Display current time (readonly)
    location = st.selectbox("Location", locations)                # Select location from predefined list
    diagnosis = st.selectbox("Diagnosis", diagnoses)              # Select diagnosis from predefined list
    service = st.selectbox("Type of Service", services)           # Select service type from predefined list

    # Submit button to trigger claim evaluation
    submitted = st.form_submit_button("Submit Claim")

# Process form submission and run fraud detection pipeline
if submitted:
    # Construct claim dictionary from form inputs
    claim = {
        "Patient ID": patient_id,
        "Provider ID": provider_id,
        "Date": date_str,
        "Time": time_str,
        "Location": location,
        "Diagnosis": diagnosis,
        "Type of service": service,
    }

    # Run the full fraud detection pipeline on the submitted claim
    result = evaluate_full_pipeline(claim)

    # Display fraud score and alerts to the user
    st.subheader("📋 Fraud Evaluation Result")
    st.metric("Fraud Score", result["fraud_score"])

    # Show alerts if any fraud indicators detected
    if result["fraud_alerts"]:
        st.write("🚩 **Alerts**")
        for alert in result["fraud_alerts"]:
            st.write(f"- {alert}")
    else:
        st.success("✅ No fraud detected.")

    # Prepare result DataFrame for saving
    result_df = pd.DataFrame([result])
    # Convert alerts list to semicolon-separated string for CSV storage
    result_df["fraud_alerts"] = result_df["fraud_alerts"].apply(lambda x: "; ".join(x))

    # Save the fraud detection result as a JSON file
    json_path = os.path.join(output_dir, "fraud_result.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=4)

    # Provide a download button for the user to download the JSON result
    with open(json_path, "rb") as f:
        st.download_button(
            label="Download Result as JSON",
            data=f,
            file_name="fraud_result.json",
            mime="application/json"
        )

    # Append the result to a CSV log file, creating it if not already present
    csv_path = os.path.join(output_dir, "fraud_results.csv")
    result_df.to_csv(csv_path, mode='a', index=False, header=not os.path.exists(csv_path))

    # Confirm to user that results were saved
    st.success("✅ Result saved as fraud_result.json and fraud_result.csv in fraud_detection_result folder.")
