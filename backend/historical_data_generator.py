import pandas as pd
import random
from datetime import datetime, timedelta
from backend.data_set import *  # Imports lists like patient_ids, provider_ids, diagnoses, services, POSs
import numpy as np
from backend.evaluate import evaluate_full_pipeline
from dotenv import set_key, load_dotenv
import sqlite3
import hashlib
import os

import warnings
warnings.filterwarnings("ignore")

# Function to generate a random datetime within the last `dhour` hours (default 24 hours)
def random_datetime_within_last_hours(dhour=24):
    now = datetime.now()
    past_hours = now - timedelta(hours=dhour)
    # Generate a random number of seconds within the last dhour
    random_dt = past_hours + timedelta(seconds=random.randint(0, int(dhour*3600)))
    return random_dt

# Function to generate a single synthetic claim record
def generate_record(dhour=24, general=False):
    # Randomly pick a patient ID from the dataset
    patient = random.choice(patient_ids)
    
    # Assign provider ID with some bias unless 'general' is True
    if general:
        # If general is True, pick any provider randomly
        provider = random.choice(provider_ids)
    else:
        # Introduce bias: 30% chance provider is 'D014', 15% chance 'H002', else random
        r = random.random()
        if r < 0.3:
            provider = "D014"
        elif r < 0.45:
            provider = "H002"
        else:
            provider = random.choice(provider_ids)
            
    provider_index = provider_ids.index(provider)
    # Randomly select a diagnosis
    diagnosis = random.choice(diagnoses)
    # Pick the corresponding service for the diagnosis (assuming matching indices)
    service = services[diagnoses.index(diagnosis)]

    POS = random.choice(POSs)

    # Generate a random timestamp within last `dhour` hours
    random_dt = random_datetime_within_last_hours(dhour=dhour)
    
    # Referral
    r = random.random()
    
    if r < 0.35:
        Referral = None
    else:
        Referral = random.choice(Referrals)
        
    if r < 0.85:
        Device = 'N/A'
    else:
        Device = random.choice(['RPM01', 'DME01'])   
        
    if r < 0.93:
        Service_Justification = 'Provided'
    else:
        Service_Justification = 'Missing'
       
    # Compose the record as a dictionary
    record = {
        'Patient ID': patient,
        'Provider ID': provider,
        'Date': random_dt.strftime("%Y-%m-%d"),   # Format date as string YYYY-MM-DD
        'Time': random_dt.strftime("%H:%M"),      # Format time as string HH:MM
        'POS': POS,
        'Diagnosis': diagnosis,
        'CPT_HCPCS': service,
        'Referral': Referral,
        'Device': Device,
        'Service_Justification': Service_Justification
    }

    return record

# Function to generate a dataset with multiple synthetic claim records
def generate_dataset(last_date_str, last_time_str, num_clean_p=350, general=False):
    try:
        # Combine to datetime
        last_dt = pd.to_datetime(f"{last_date_str} {last_time_str}")
    except:
        now = datetime.now()
        last_dt = now - timedelta(hours=48)
    now_dt = datetime.now()
    time_gap_hours = (now_dt - last_dt).total_seconds() / 3600.0
    
    num_clean = int(num_clean_p*time_gap_hours/24)
    
    rows = []

    # Generate `num_clean` number of synthetic records
    for i in range(num_clean):
        rows.append(generate_record(dhour=time_gap_hours, general=general))

    # Convert list of records (dictionaries) to a pandas DataFrame
    history_df = pd.DataFrame(rows)
    
    if len(history_df) > 0:
    
        # Fraud Score
        history_df["State"] = history_df["POS"]
       
        # Combine date and time columns to a single datetime column for sorting
        history_df['datetime'] = pd.to_datetime(history_df['Date'] + ' ' + history_df['Time'])
        
        # Sort by datetime
        history_df = history_df.sort_values('datetime').reset_index(drop=True)
        
        # Drop the helper column if you don't need it
        history_df = history_df.drop(columns=['datetime'])
         
        # add kickback
        history_df[['kickback']] = 0
        
        # add multiple_unnecessary_features
        history_df[['num_services', 'redundant', 'avg_compatibility', 'duplicate']] = 0
       
        # add unnecessary_lab_features
        history_df[['freq_30d', 'redundant_flag', 'overused_provider']] = 0
    
        # add upcoading_features
        history_df[['severity_ratio', 'scope_violation', 'age_flag']] = 0
    
        # add waste_features
        history_df[['repeat_violation', 'freq_violation', 'over_screening', 'provider_util']] = 0
    
        # add abuse_features
        history_df[['visit_count', 'repeat_same_service', 'provider_util', 'high_cost_flag']] = 0    
        
        # add scores
        history_df[["Fraud Score", "Waste Score", "Abuse Score", "Alerts"]] = 0    
            
    return history_df
    

# Main block to test and save dataset as sqlite when this script is run directly
def generate_history_data(last_date_str, last_time_str, old_history_data):
    # Generate synthetic records with `general=True` 
    
    history_df = generate_dataset(last_date_str, last_time_str, num_clean_p=13000, general=True)
    
    if len(history_df)>0:
        updated_history = pd.concat([old_history_data, history_df], ignore_index=True)
    else:
        updated_history = old_history_data

    for k in range(len(old_history_data), len(updated_history)):
        row = updated_history.iloc[k]
        first_rows = updated_history.head(k)
        
        result, df = evaluate_full_pipeline(first_rows, row)
        
        df.at[df.index[k], 'State'] = updated_history.at[updated_history.index[k], 'State']

        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df['Date'] = df['Date'].dt.strftime("%Y-%m-%d")

        df = df.loc[:, ~df.columns.duplicated()]
        updated_history.loc[updated_history.index[k], :] =  df.iloc[k]
        
        updated_history.loc[updated_history.index[k], ['Fraud Score', 'Waste Score', 'Abuse Score']] = \
            [result['fraud_score'], result['waste_score'], result['abuse_score']]
     
        total_alerts = len(result['fraud_alerts']) + len(result['waste_alerts']) + len(result['abuse_alerts'])
              
        updated_history.at[updated_history.index[k], 'Alerts'] = total_alerts
    # ---------------------------
    # Save DataFrame to SQLite
    # ---------------------------
    conn = sqlite3.connect('data/history_data.db')
    #history_df.to_sql('data_history', conn, if_exists='append', index=False)
    updated_history.to_sql('data_history', conn, if_exists='replace', index=False)
    
    # ---------------------------
    # Compute SHA-256 of data
    # ---------------------------
    # For reproducible hash: sort + consistent format
    df_bytes = updated_history.sort_index().to_csv(index=False).encode('utf-8')
    hash_digest = hashlib.sha256(df_bytes).hexdigest()
    
    # ---------------------------
    # Save hash to metadata table
    # ---------------------------
    # Create a table if not exists
    conn.execute("""
    CREATE TABLE IF NOT EXISTS metadata (
        key TEXT PRIMARY KEY,
        value TEXT
    )
    """)
    conn.execute("""
    INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)
    """, ('sha256', hash_digest))
    
    conn.commit()
    conn.close()
       
    # Path to .env file
    env_path = '.env'
        
    # Write or update the key
    set_key(env_path, 'HISTORY_DF_HASH', hash_digest)
  
    load_dotenv(override=True)
    stored_hash = os.getenv('HISTORY_DF_HASH')
        
    # ---------------------------
    # Compute hash again
    # ---------------------------
    df_bytes = updated_history.sort_index().to_csv(index=False).encode('utf-8')
    computed_hash = hashlib.sha256(df_bytes).hexdigest()
   
    # ---------------------------
    # Compare and verify
    # ---------------------------
    if stored_hash == computed_hash:
        return updated_history
    else:
        return None
def generate_history(history_df):
    
    # ---------------------------
    # Get last timestamp
    # ---------------------------

    last_date_str = history_df["Date"].max()  
    last_time_str = history_df[history_df["Date"] == last_date_str]["Time"].max()  
       
    # ---------------------------
    # Generate new synthetic data
    # ---------------------------

    # Generate new records; adjust number as needed
    new_df = generate_history_data(last_date_str, last_time_str, history_df)
    
    return new_df
        
if __name__ == "__main__":
    # ---------------------------
    # Load DataFrame from SQLite
    # ---------------------------
    conn = sqlite3.connect('data/history_data.db')
    history_df = pd.read_sql_query("SELECT * FROM data_history", conn)
    conn.close()
    
    #history_df = history_df.iloc[0:0]
    history_df = generate_history(history_df)
