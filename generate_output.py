import pandas as pd
import json
from datetime import datetime
from rule_engine import load_rules, evaluate_rules  # from earlier code
from tier2_comparator import run_tier2_checks       # optional: add to rule_engine if combined

def evaluate_claim_and_output(claim_row, history_df, rules, provider_role="doctor"):
    # Step 1: Tier 1 & Tier 2 RBA evaluation
    tier1_score, tier1_alerts = evaluate_rules(claim_row, history_df, rules, provider_role)

    score = tier1_score

    # Combine alerts
    all_alerts = tier1_alerts

    # Enrich claim with fraud metadata
    output_row = claim_row.copy()
    output_row['fraud_score'] = score
    output_row['fraud_alerts'] = all_alerts
    output_row['timestamp'] = datetime.now().isoformat()

    return output_row
def write_fraud_csv(result_row, filename="fraud_results.csv"):
    df = pd.DataFrame([result_row])
    df['fraud_alerts'] = df['fraud_alerts'].apply(lambda x: "; ".join(x))  # Flatten list
    df.to_csv(filename, mode='a', index=False, header=not pd.io.common.file_exists(filename))
    print(f"✅ Fraud result appended to {filename}")
def write_fraud_json(result_row, filename="fraud_result.json"):
    with open(filename, "w") as f:
        json.dump(result_row, f, indent=4)
    print(f"✅ Fraud result written to {filename}")

