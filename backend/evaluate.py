import pandas as pd
from backend.rule_engine import evaluate_rules, load_rules, load_waste_abuse_rules, evaluate_waste_abuse
from backend.ai_model import batch_run_fast, run_all  # Now use the vectorized pipeline
from joblib import Parallel, delayed

# Load your rule sets once
rules = load_rules()
waste_rules = load_waste_abuse_rules()


def append_claim_to_df(df, row):
    """
    Adds the new claim row to the existing historical DataFrame.
    Ensures column names are consistent.
    """
    row_df = pd.DataFrame([{
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time'),
        'POS': row.get('POS'),
        'Diagnosis': row['Diagnosis'],
        'CPT_HCPCS': row['CPT_HCPCS']
    }])
    return pd.concat([df, row_df], ignore_index=True)


# === Full Pipeline ===

def evaluate_full_pipeline(history_df, row):
    """
    Runs rules, waste/abuse, and AI vectorized models for the given claim row.
    Combines all results and updates the historical DataFrame.
    """

    # === 1. Rule Engine ===
    score, alerts, pattern_scores = evaluate_rules(row, history_df, rules)
    result = row.copy()
    result["fraud_score"] = score
    result["fraud_alerts"] = alerts
    result["pattern_scores"] = pattern_scores
    result["t1_score"] = pattern_scores["t1_score"]
    result["t1_alerts"] = pattern_scores["t1_alerts"]    

    waste_score, abuse_score, waste_alerts, abuse_alerts = evaluate_waste_abuse(row, history_df, waste_rules)
    result["waste_score"] = round(waste_score, 2)
    result["abuse_score"] = round(abuse_score, 2)
    result["waste_alerts"] = waste_alerts
    result["abuse_alerts"] = abuse_alerts
    result["T1_flagged"] = pattern_scores["T1_flagged"]
    result["T2_flagged"] = pattern_scores["T2_flagged"]
    result["frauds"] = pattern_scores["frauds"]


    # === 2. Prepare history DataFrame ===
    if history_df.empty:
        print("[WARN] Empty history — AI will default to 0 scores.")

    try:
        history_df_full = append_claim_to_df(history_df, row)
    except Exception as e:
        print(f"[ERROR] Could not append row: {e}")
        return result, history_df

    # === 3. Run vectorized AI detectors ===
    #results, updated_df = batch_run_fast(history_df_full)
    results, updated_df = run_all(history_df_full)

    # === 4. Add the AI scores to the last row ===
    for score_name, score_value in results.items():
        updated_df.at[updated_df.index[-1], score_name] = score_value

    # === 4. Attach AI scores to result dict ===
    last = updated_df.iloc[-1]

    result['AI_kickback_scheme_fraud_score'] = round(last.get('kickback', 0.0), 2)
    result['AI_multiple_unnecessary_services_fraud_score'] = round(last.get('multiple_unnecessary_services', 0.0), 2)
    result['AI_unnecessary_lab_fraud_score'] = round(last.get('unnecessary_lab_tests', 0.0), 2)
    result['AI_up_coding_fraud_score'] = round(last.get('upcoding', 0.0), 2)
    result['AI_waste_score'] = round(last.get('waste', 0.0), 2)
    result['AI_abuse_score'] = round(last.get('abuse', 0.0), 2)
    
    result['hybrid_kickback_score'] =  0
    result['hybrid_kickback_alert'] =  []   
    result['hybrid_multiple_unnecessary_score'] =  0
    result['hybrid_multiple_unnecessary_alert'] =  []
    
    result['hybrid_unnecessary_lab_score'] =  0
    result['hybrid_unnecessary_lab_alert'] =  []
    result['hybrid_upcoding_score'] =  0
    result['hybrid_upcoding_alert'] =  []   
    

    # === 5. Hybrid model ===
    if result['AI_kickback_scheme_fraud_score'] > 0.1 and pattern_scores.get('kickback', 0) > 0: ###
        result["fraud_score"] += pattern_scores['kickback']
        result["fraud_alerts"].append(pattern_scores.get('kickback_alert', 'Kickback Pattern'))
        result['hybrid_kickback_score'] =  pattern_scores['kickback']
        result['hybrid_kickback_alert'] =  [pattern_scores.get('kickback_alert', 'Kickback Pattern')]
        


    if result['AI_multiple_unnecessary_services_fraud_score'] > 0.6 and pattern_scores.get('multiple_unnecessary_services', 0) > 0:
        result["fraud_score"] += pattern_scores['multiple_unnecessary_services']
        result["fraud_alerts"].append(pattern_scores.get('multiple_unnecessary_services_alert', 'Multiple Unnecessary Services'))
        result['hybrid_multiple_unnecessary_score'] =  pattern_scores['multiple_unnecessary_services']
        result['hybrid_multiple_unnecessary_alert'] =  [pattern_scores.get('multiple_unnecessary_services_alert', 'Multiple Unnecessary Services')]
        

    if result['AI_unnecessary_lab_fraud_score'] > 0.6 and pattern_scores.get('unnecessary_lab', 0) > 0:
        result["fraud_score"] += pattern_scores['unnecessary_lab']
        result["fraud_alerts"].append(pattern_scores.get('unnecessary_lab_alert', 'Unnecessary Lab'))
        result['hybrid_unnecessary_lab_score'] =  pattern_scores['unnecessary_lab']
        result['hybrid_unnecessary_lab_alert'] =  [pattern_scores.get('unnecessary_lab_alert', 'Unnecessary Lab')]
        

    if result['AI_up_coding_fraud_score'] > 0.6 and pattern_scores.get('upcoding', 0) > 0:
        result["fraud_score"] += pattern_scores['upcoding']
        result["fraud_alerts"].append(pattern_scores.get('upcoding_alert', 'Upcoding'))
        result['hybrid_upcoding_score'] =  pattern_scores['upcoding']
        result['hybrid_upcoding_alert'] =  [pattern_scores.get('upcoding_alert', 'Upcoding')]

    # hybrid waste/abuse
    if result['AI_waste_score'] > 0.4:
        result["hybrid_waste_score"] = round(result["waste_score"], 2)
        result["hybrid_waste_alerts"] = result['waste_alerts']
    else:
        result["hybrid_waste_score"] = 0
        result["hybrid_waste_alerts"] = []     
        
    if result['AI_abuse_score'] > 0.4:
        result["hybrid_abuse_score"] = round(result["abuse_score"], 2)
        result["hybrid_abuse_alerts"] = result['abuse_alerts']
    else:
        result["hybrid_abuse_score"] = 0
        result["hybrid_abuse_alerts"] = []             
        
    return result, updated_df

