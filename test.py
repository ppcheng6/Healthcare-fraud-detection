import pandas as pd
import json
from datetime import datetime, timedelta
import os
from pathlib import Path
import random

from rule_engine import load_rules, evaluate_rules, load_waste_abuse_rules, evaluate_waste_abuse
from data_set import *  # patient_ids, provider_ids, POSs, diagnoses, order_data
from historical_data_generator import generate_dataset
from ai_model import *

# --- App Setup ---
output_dir = "fraud_detection_result"
os.makedirs(output_dir, exist_ok=True)

rules = load_rules()
history_df = generate_dataset(num_clean=250, dhour=24, general=True)

# --- Evaluation Logic ---
def evaluate_full_pipeline(row):
    score, alerts = evaluate_rules(row, history_df, rules)
    result = row.copy()
    result["fraud_score"] = score
    result["fraud_alerts"] = alerts
    
    waste_rules = load_waste_abuse_rules()
    waste_score, abuse_score, waste_alerts, abuse_alerts = evaluate_waste_abuse(row, history_df, waste_rules)
    
    result["waste_score"] = waste_score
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
    
now = datetime.now()
date_str = now.strftime("%Y-%m-%d")
time_str = now.strftime("%H:%M")
case_type = "Order service"

if case_type == "General service":
    claim = {
        "Patient ID": "P011",
        "Provider ID": "D014",
        "Date": date_str,
        "Time": time_str,
        "POS": "",
        "Diagnosis": "J18 (Pneumonia)",
        "Order": "",
        "Type of service": "Chest CT",
        "Order_service":False
    }
elif case_type == "Order service":
    claim = {
        "Patient ID": "P001",
        "Provider ID": "D001",
        "Date": date_str,
        "Time": time_str,
        "POS": "2 Elm Street",
        "Diagnosis": "J18 (Pneumonia)",
        "Type of service": "Chest CT",
        "Vendor's service": "Chest CT",
        "Order_service":True
    }

result = evaluate_full_pipeline(claim)

# Check for same-day services by same provider
matched_services = history_df[
    (history_df["Provider ID"] == claim["Provider ID"]) &
    (history_df["Date"] == claim["Date"])
]

score = result["fraud_score"]
result["fraud_alerts"] = "; ".join(result["fraud_alerts"])
result["waste_alerts"] = "; ".join(result["waste_alerts"])
result["abuse_alerts"] = "; ".join(result["abuse_alerts"])
result["Order_service"] =  "Order" if result.get("Order_service") else "General"
waste_score = result["waste_score"]
abuse_score = result["abuse_score"]

print("score:", score)
print("fraud_alerts:", result["fraud_alerts"])

print("waste_score:", waste_score)
print("waste_alerts:", result["waste_alerts"])

print("abuse_score:", abuse_score)
print("abuse_alerts:", result["abuse_alerts"])

output_dir = "fraud_detection_result"

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
json_path = Path(output_dir) / f"violations_log_{timestamp}.json"
with open(json_path, "w") as f:
    json.dump(result, f, indent=2)

csv_path = Path(output_dir) / "violations_logs.csv"
pd.DataFrame([result]).to_csv(csv_path, mode='a', index=False, header=not csv_path.exists())
