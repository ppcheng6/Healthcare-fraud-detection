import os
import random
from datetime import datetime, timedelta
import pandas as pd

from rule_engine import load_rules
from generate_output import evaluate_claim_and_output
from generate_output import write_fraud_json, write_fraud_csv
from historical_data_generator import generate_dataset
from data_set import *
from rule_engine import *
import warnings
warnings.filterwarnings("ignore")

# Create folder
folder_name = "synthetic_data"
os.makedirs(folder_name, exist_ok=True)

# generate historical data
history_df = generate_dataset(num_clean=300, dhour= 24)

rules = load_rules()

# Number of synthetic records to generate per rule
n = 10

def generate_claim():
    patient = random.choice(patient_ids)
    provider = random.choice(provider_ids)
    diagnosis = random.choice(diagnoses)
    service = services[diagnoses.index(diagnosis)]  # aligned for simplicity
    location = random.choice(locations)
    now = datetime.now()

    return {
        'Patient ID': patient,
        'Provider ID': provider,
        'Date': now.strftime("%Y-%m-%d"),
        'Time': now.strftime("%H:%M"),
        'Location': location,
        'Diagnosis': diagnosis,
        'Type of service': service,
    }

def generate_claim2():
    patient = random.choice(patient_ids)
    if random.random() < 0.3:
        provider = "D014"
    else:
        provider = random.choice(provider_ids)
    diagnosis = random.choice(diagnoses)
    service = services[diagnoses.index(diagnosis)]  # aligned for simplicity
    location = random.choice(locations)
    now = datetime.now()

    return {
        'Patient ID': patient,
        'Provider ID': provider,
        'Date': now.strftime("%Y-%m-%d"),
        'Time': now.strftime("%H:%M"),
        'Location': location,
        'Diagnosis': diagnosis,
        'Type of service': service,
    }
# generate claim with Known Fraud Pattern Signatures
def generate_pattern_match_claim():
    pattern = random.choice(pattern_signatures)

    claim = {
        'Patient ID': random.choice(patient_ids),
        'Provider ID': random.choice(provider_ids),
        'Date': datetime.now().strftime("%Y-%m-%d"),
        'Time': datetime.now().strftime("%H:%M"),
        'Location': random.choice(locations),
        'Diagnosis': random.choice(diagnoses),
        'Type of service': random.choice(services),
    }

    # Override fields to match the pattern
    for key, value in pattern.items():
        claim[key] = value

    return claim

# generate claim with hosital provider
def generate_hospital_claim():
    hosital_provider_ids = ["H001", "H002"]
    patient = random.choice(patient_ids)
    provider = random.choice(hosital_provider_ids)
    diagnosis = random.choice(diagnoses)
    service = services[diagnoses.index(diagnosis)]  # aligned for simplicity
    location = random.choice(locations)
    now = datetime.now()

    return {
        'Patient ID': patient,
        'Provider ID': provider,
        'Date': now.strftime("%Y-%m-%d"),
        'Time': now.strftime("%H:%M"),
        'Location': location,
        'Diagnosis': diagnosis,
        'Type of service': service,
    }

#Claim Generator for sector_specific_check
def generate_sector_specific_claim():
    sector = random.choice(list(known_sector_flags.keys()))
    flag = random.choice(known_sector_flags[sector])

    claim = {
        'Patient ID': random.choice(patient_ids),
        'Provider ID': random.choice(provider_ids),
        'Date': datetime.now().strftime("%Y-%m-%d"),
        'Time': datetime.now().strftime("%H:%M"),
        'Location': random.choice(locations),
        'Diagnosis': random.choice(diagnoses),
        'Type of service': flag,  # Simulate flag as service name
    }

    # Ensure the provider role suggests this sector
    provider_id = claim["Provider ID"]
    provider_roles[provider_id] = sector

    return claim

def get_rule_field(row, rule):
    return row.get("Patient ID") if 'patient' in rule['field'] else row.get("Provider ID")

def evaluate_rule(rule, claim, history_df):
    """Evaluates a single claim against a single rule. Returns True if valid, False if invalid."""
    row = claim
    
    if rule['type'] == 'revoked_check':
        return lookup(get_rule_field(row, rule), rule['dataset'])
    elif rule['type'] == 'deceased_check':
        return not lookup(get_rule_field(row, rule), rule['dataset'])
    elif rule['type'] == 'absent_check':
        return not lookup(get_rule_field(row, rule), rule['dataset'])
    elif rule['type'] == 'revoked_provider_check':
        return not lookup(get_rule_field(row, rule), rule['dataset'])
    elif rule['type'] == 'absent_provider_check':
        return not lookup(get_rule_field(row, rule), rule['dataset'])
    elif rule['type'] == 'provider_service_check':
        return provider_service_check(row['Type of service'], provider_roles.get(row['Provider ID'], ""), allowed_roles)
    elif rule['type'] == 'co_presence_check':
        return not co_presence_check(row["Patient ID"], row["Provider ID"], row["Date"], row["Time"], presence_logs)

    if rule['type'] == 'service_evidence_check':
        return not service_evidence_check(row["Patient ID"], row["Provider ID"], row["Type of service"], row["Date"], evidence_logs)
    elif rule['type'] == 'location_time_check':
        return not location_time_check(history_df, row, rule['threshold_minutes'])
    elif rule['type'] == 'daily_volume_check':
        return not daily_volume_check(history_df, row, rule['threshold'], rule['time_window_minutes'])
    elif rule['type'] == 'duplicate_service_check':
        
        history_df_ = history_df.copy()
               
        if random.random()<0.5:
            history_df_ = history_df_.dropna()
            history_df_.loc[len(history_df_)] = row
            
        return not duplicate_service_check(history_df_, row, rule['time_window_days'])
    elif rule['type'] == 'extra_day_billing_check':
        return not extra_day_billing_check(row["Patient ID"], row["Type of service"], history_df)
    elif rule['type'] == 'overlap_service_check':
        return not overlap_service_check(row["Provider ID"], row["Date"], row["Time"], history_df)
    elif rule['type'] == 'upcoding_check':
        return not upcoding_check(row["Diagnosis"], row["Type of service"], row["value"], cpt_value_map)
    elif rule['type'] == 'contractor_upcoding_check':
        return not contractor_upcoding_check(row["Provider ID"], row["Type of service"], contractor_scope_map)
    elif rule['type'] == 'value_manipulation_check':
        return not value_manipulation_check(row["Type of service"], float(row.get("billed_amount", 0)), standard_service_values)
    elif rule['type'] == 'unnecessary_test_check':
        return not unnecessary_test_check(row["Diagnosis"], row["Type of service"], diagnosis_service_map)
    elif rule['type'] == 'redundant_test_check':
        return not redundant_test_check(row["Patient ID"], row["Type of service"], row["Date"], row["Time"], history_df)
    elif rule['type'] == 'referral_collusion_check':
        if random.random()<0.5:
            Referrer_ID = row["Provider ID"]
        else:
            Referrer_ID = ""
        return not referral_collusion_check(row["Provider ID"], Referrer_ID, history_df)
    elif rule['type'] == 'pattern_match_check':
        return not pattern_match_check(row, pattern_signatures)
    elif rule['type'] == 'sector_specific_check':
        return not sector_specific_check(row["Type of service"],
                                         provider_roles.get(row["Provider ID"], ""),
                                         rule['params']["sector"],
                                         known_sector_flags)
    elif rule['type'] == 'homebound_check':
        return not homebound_check(row["Patient ID"], history_df, homebound_registry)
    elif rule['type'] == 'hospital_behavior_check':
        return not hospital_behavior_check(row["Provider ID"], row["Location"], row["Date"], history_df)
    elif rule['type'] == 'nursing_home_check':
        return not sector_specific_check(row["Type of service"],
                                         provider_roles.get(row["Provider ID"], ""),
                                         "home_health",
                                         known_sector_flags)
    elif rule['type'] == 'telehealth_service_check':
        return not telehealth_co_presence_check(row["Patient ID"], row["Provider ID"],
                                                row["Date"], row["Time"],
                                                telehealth_presence_logs)
    else:
        return True  # Default fallback: treat as valid

def process_rules(rules, tier_label):
        
    for rule in rules:

        print(rule["type"])

        #if rule['type'] == "co_presence_check":
        #    continue

        valid_data = []
        invalid_data = []

        i = 0
        while i < n:
           
            if rule["type"] == "overlap_service_check":
                claim = generate_claim2()
            else:
                claim = generate_claim()
            
            if rule["type"] == "co_presence_check" and random.random() < 0.3:
                presence_logs.loc[len(presence_logs)] = claim

            if rule["type"] == "service_evidence_check" and random.random() < 0.7:
                evidence_logs.loc[len(evidence_logs)] = claim            
            
            if rule["type"] == "telehealth_service_check" and random.random() < 0.3:
                telehealth_presence_logs.loc[len(telehealth_presence_logs)] = claim
                
            if rule["type"] == "pattern_match_check":
                if random.random() < 0.5:
                    claim = generate_pattern_match_claim()
                else:
                    claim = generate_claim()
            if rule["type"] == "sector_specific_check":
                if random.random() < 0.5:
                    claim = generate_sector_specific_claim()
                else:
                    claim = generate_claim()     
                    
            if rule["type"] == "hospital_behavior_check":
               
                claim = generate_hospital_claim()
                
            if rule["type"] == "nursing_home_check":
                if random.random() < 0.5:
                    claim = generate_sector_specific_claim()
                else:
                    claim = generate_claim()                             
            if rule["type"] == "upcoding_check":
                claim = generate_claim() 
                claim["value"] = random.choice(["Low", "Medium", "High"])

            is_valid = evaluate_rule(rule, claim, history_df)

            if is_valid:
                valid_data.append(claim)
            else:
                invalid_data.append(claim)

            i = min(len(valid_data), len(invalid_data))  # ensure balance

        df_valid = pd.DataFrame(valid_data)
        df_invalid = pd.DataFrame(invalid_data)

        rule_safe_name = rule['name'].replace(" ", "_")
        category_name = rule['category'].replace(" ", "_")
                
        valid_path = os.path.join(folder_name, f"{tier_label}.{category_name}.{rule_safe_name}_valid.csv")
        valid_path = valid_path.replace("/", "_").replace(" ", "_")
        
        invalid_path = os.path.join(folder_name, f"{tier_label}.{category_name}.{rule_safe_name}_invalid.csv")
        invalid_path = invalid_path.replace("/", "_").replace(" ", "_")
        
        try:
            df_valid.to_csv(valid_path, index=False)
        except:
            pass
        
        try:
            df_invalid.to_csv(invalid_path, index=False)
        except:
            pass

# Process Tier 1 and Tier 2 rules
process_rules(rules['tier1'], "Tier1")
process_rules(rules['tier2'], "Tier2")

print("Data generation completed. Files saved in 'synthetic data' folder.")
