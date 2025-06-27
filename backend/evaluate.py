# evaluate.py
from rule_engine import evaluate_rules, load_rules, load_waste_abuse_rules, evaluate_waste_abuse
from ai_model import *
from historical_data_generator import generate_dataset

history_df = generate_dataset(num_clean=350, dhour=24, general=True)
rules = load_rules()
waste_rules = load_waste_abuse_rules()

def append_claim_to_df(df, row):
    row_df = pd.DataFrame([{
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time'),
        'Location': row.get('Location'),
        'Diagnosis': row['Diagnosis'],
        'Type of service': row['Type of service']
    }])
    return pd.concat([df, row_df], ignore_index=True)

# --- Evaluation Logic ---
def evaluate_full_pipeline(row):
    score, alerts = evaluate_rules(row, history_df, rules)
    result = row.copy()
    result["fraud_score"] = score
    result["fraud_alerts"] = alerts

    waste_score, abuse_score, waste_alerts, abuse_alerts = evaluate_waste_abuse(row, history_df, waste_rules)
    result["waste_score"] = round(waste_score, 2)
    result["abuse_score"] = round(abuse_score, 2)
    result["waste_alerts"] = waste_alerts
    result["abuse_alerts"] = abuse_alerts

    # --- AI  ---
    history_df_full = append_claim_to_df(history_df, row)
    result['AI_kickback_scheme_fraud_score'] = round(kickback_scheme(history_df_full), 2)
    result['AI_multiple_unnecessary_services_fraud_score'] = round(multiple_unnecessary_services(history_df_full), 2)
    result['AI_unnecessary_lab_fraud_score'] = round(unnecessary_lab_tests_completed(history_df_full), 2)
    result['AI_up_coding_fraud_score'] = round(up_coding_serverice(history_df_full), 2)
    result['AI_waste_score'] = round(waste_detection(history_df_full), 2)
    result['AI_abuse_score'] = round(abuse_detection(history_df_full), 2)

    return result, history_df
