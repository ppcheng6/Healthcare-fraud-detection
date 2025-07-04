# evaluate.py
from rule_engine import evaluate_rules, load_rules, load_waste_abuse_rules, evaluate_waste_abuse
from ai_model import *

rules = load_rules()
waste_rules = load_waste_abuse_rules()

def append_claim_to_df(df, row):
    row_df = pd.DataFrame([{
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time'),
        'POS': row.get('POS'),
        'Diagnosis': row['Diagnosis'],
        'Type of service': row['Type of service']
    }])
    return pd.concat([df, row_df], ignore_index=True)


# --- Evaluation Logic ---
def evaluate_full_pipeline(history_df, row):
    score, alerts, pattern_scores = evaluate_rules(row, history_df, rules)
    result = row.copy()
    result["fraud_score"] = score
    result["fraud_alerts"] = alerts
    result["pattern_scores"] = pattern_scores

    waste_score, abuse_score, waste_alerts, abuse_alerts = evaluate_waste_abuse(row, history_df, waste_rules)
    result["waste_score"] = round(waste_score, 2)
    result["abuse_score"] = round(abuse_score, 2)
    result["waste_alerts"] = waste_alerts
    result["abuse_alerts"] = abuse_alerts

    # --- AI  ---
    if history_df.empty:
        print("[WARN] Empty historical data — AI models may not work well.")
        
    result['AI_kickback_scheme_fraud_score'] = 0.0
    result['AI_multiple_unnecessary_services_fraud_score'] = 0.0
    result['AI_unnecessary_lab_fraud_score'] = 0.0
    result['AI_up_coding_fraud_score'] = 0.0
    result['AI_waste_score'] = 0.0
    result['AI_abuse_score'] = 0.0


    try: 
        history_df_full = append_claim_to_df(history_df, row)
    except:
        return result, history_df
    
    history_df_full.rename(columns={
        'Patient ID': 'patient_id',
        'Provider ID': 'provider_id',
        'Diagnosis': 'icd_code',
        'Type of service': 'cpt_code',
        'Date': 'service_date'
    }, inplace=True)
    
    try:
        
        result['AI_kickback_scheme_fraud_score'] = round(kickback_scheme(history_df_full), 2)
    
    except Exception as e:
        
        print(f"[WARN] kickback_scheme failed: {e}")
    
    try: 
        result['AI_multiple_unnecessary_services_fraud_score'] = round(multiple_unnecessary_services(history_df_full), 2)
    except Exception as e:
        
        print(f"[WARN] multiple_unnecessary_services failed: {e}")
    
    try:
        result['AI_unnecessary_lab_fraud_score'] = round(unnecessary_lab_tests_completed(history_df_full), 2)
    except Exception as e:
        
        print(f"[WARN] unnecessary_lab failed: {e}")
    
    try:
        result['AI_up_coding_fraud_score'] = round(up_coding_service(history_df_full), 2)
    except Exception as e:
        
        print(f"[WARN] up_coding failed: {e}")
    
    try:       
        result['AI_waste_score'] = round(waste_detection(history_df_full), 2)
    except Exception as e:
        
        print(f"[WARN] waste failed: {e}")
    
    try:
        result['AI_abuse_score'] = round(abuse_detection(history_df_full), 2)
    except Exception as e:
        
        print(f"[WARN] abuse failed: {e}")    
    
    #rule confidence scoring and AI-model blending
    
    if result['AI_kickback_scheme_fraud_score'] > 0.6 and result["pattern_scores"]['kickback'] > 0:
        result["fraud_score"] += result["pattern_scores"]['kickback']
        result["fraud_alerts"].append(result["pattern_scores"]['kickback_alert'])

    if result['AI_multiple_unnecessary_services_fraud_score'] > 0.6 and  result["pattern_scores"]['multiple_unnecessary_services'] > 0:
        result["fraud_score"] += result["pattern_scores"]['multiple_unnecessary_services']
        result["fraud_alerts"].append(result["pattern_scores"]['multiple_unnecessary_services_alert'])
        
    if result['AI_unnecessary_lab_fraud_score'] > 0.6 and result["pattern_scores"]['unnecessary_lab'] > 0:
        result["fraud_score"] += result["pattern_scores"]['unnecessary_lab']
        result["fraud_alerts"].append(result["pattern_scores"]['unnecessary_lab_alert'])
        
    if result['AI_up_coding_fraud_score'] > 0.6 and result["pattern_scores"]['upcoding'] > 0:
        result["fraud_score"] += result["pattern_scores"]['upcoding']
        result["fraud_alerts"].append(result["pattern_scores"]['upcoding_alert'])    
        
    result["waste_score"] = round(waste_score, 2) * 0.7 + result['AI_waste_score'] * 0.3
    result["abuse_score"] = round(abuse_score, 2) * 0.7 + result['AI_abuse_score'] * 0.3
    
    return result, history_df_full
