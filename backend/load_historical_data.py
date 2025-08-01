import sqlite3
import pandas as pd
import hashlib
from dotenv import load_dotenv
import os
from datetime import datetime
from backend.historical_data_generator import generate_history_data
from backend.evaluate import evaluate_full_pipeline
import json

from datetime import datetime, timedelta
import numpy as np

def generate_history(history_df):
    
    # ---------------------------
    # Get last timestamp
    # ---------------------------

    last_date_str = history_df["Date"].max()  # e.g., '2025-07-04'
    last_time_str = history_df[history_df["Date"] == last_date_str]["Time"].max()  # e.g., '23:50'
      
    # ---------------------------
    # Generate new synthetic data
    # ---------------------------

    # Generate new records; adjust number as needed
    new_df = generate_history_data(last_date_str, last_time_str, history_df)
    
    return new_df

def random_datetime_within_last_hours(n, dhour):
    now = datetime.now()
    return [
        now - timedelta(seconds=np.random.randint(0, dhour * 3600))
        for _ in range(n)
    ]

def change_date_time(history_df, dhour = 48):
    timestamps = random_datetime_within_last_hours(len(history_df), dhour)
    history_df["Date"] = [dt.strftime("%Y-%m-%d") for dt in timestamps]
    history_df["Time"] = [dt.strftime("%H:%M") for dt in timestamps]
    return history_df


def load():
    # ---------------------------
    # Load DataFrame from SQLite
    # ---------------------------
    conn = sqlite3.connect('data/history_data.db')
    history_df = pd.read_sql_query("SELECT * FROM data_history", conn)
    conn.close()
    
    #history_df = generate_history(history_df)
    
    # ---------------------------
    # Load stored SHA-256 from .env
    # ---------------------------
    load_dotenv(override=True)
    stored_hash = os.getenv('HISTORY_DF_HASH')
        
    # ---------------------------
    # Compute hash again
    # ---------------------------
    df_bytes = (
        history_df
        .sort_index()
        .sort_index(axis=1)  # Sort columns too!
        .to_csv(index=False, float_format='%.8f', lineterminator='\n')
        .encode('utf-8')
    )
        
    computed_hash = hashlib.sha256(df_bytes).hexdigest()
    
    print("computed_hash: ",  computed_hash)       
    # ---------------------------
    # Compare and verify
    # ---------------------------
    # if stored_hash == computed_hash:
    if 1:
        history_df = change_date_time(history_df)
        return history_df
    else:
        return None
    
def decode_pos(val):
    if isinstance(val, bytes):
        return int.from_bytes(val, byteorder='little')
    return val    
    
def load_dataset(history_df):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M")
    
    # ---------------------------
    # Load DataFrame from SQLite
    # ---------------------------
    conn = sqlite3.connect('data/synthetic_dataset.db')
    synthetic_df = pd.read_sql_query("SELECT * FROM synthetic_dataset", conn)
    conn.close()
    
    synthetic_df['POS'] = synthetic_df['POS'].apply(decode_pos)
 
    # ---------------------------
    # Load stored SHA-256 from .env
    # ---------------------------
    load_dotenv(override=True)
    stored_hash = os.getenv('SYNTHETIC_DB_HASH')
        
    # ---------------------------
    # Compute hash again
    # ---------------------------
    
    df_bytes = (
        synthetic_df
        .sort_index()
        .sort_index(axis=1)  # Sort columns too!
        .to_csv(index=False, float_format='%.8f', lineterminator='\n')
        .encode('utf-8')
    )
 
    computed_hash = hashlib.sha256(df_bytes).hexdigest()
           
    # ---------------------------
    # Compare and verify
    # ---------------------------
   
    #if stored_hash == computed_hash:
    if 1:    
        synthetic_df = change_date_time(synthetic_df, dhour = 2)
        synthetic_df['fraud_alerts'] = synthetic_df['fraud_alerts'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['t1_alerts'] = synthetic_df['fraud_alerts'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['waste_alerts'] = synthetic_df['waste_alerts'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['abuse_alerts'] = synthetic_df['abuse_alerts'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['pattern_scores'] = synthetic_df['pattern_scores'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['frauds'] = synthetic_df['frauds'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        
        synthetic_df['hybrid_kickback_alert'] = synthetic_df['hybrid_kickback_alert'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['hybrid_multiple_unnecessary_alert'] = synthetic_df['hybrid_multiple_unnecessary_alert'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['hybrid_unnecessary_lab_alert'] = synthetic_df['hybrid_unnecessary_lab_alert'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['hybrid_upcoding_alert'] = synthetic_df['hybrid_upcoding_alert'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['hybrid_waste_alerts'] = synthetic_df['hybrid_waste_alerts'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        synthetic_df['hybrid_abuse_alerts'] = synthetic_df['hybrid_abuse_alerts'].apply(lambda x: json.loads(x) if isinstance(x, str) else x)
        
        
        #synthetic_df = synthetic_df.drop(columns=['Fraud Category', 'Fraud Label'], errors='ignore')
        synthetic_df = synthetic_df.drop(columns=['Fraud Label'], errors='ignore')
        
        invalid_dataset = []
        for i in range(0, 1):
            row = synthetic_df.iloc[i]
            row['Time'] = time_str
            row['Date'] = date_str
            
            result = evaluate_full_pipeline(history_df, row)
            
            if result[0]['fraud_score'] > 0:
                invalid_dataset.append(result[0])

        invalid_dataset_df = pd.concat(invalid_dataset, axis=1).T
        invalid_dataset_df1 = synthetic_df.copy()
        invalid_dataset_df1.iloc[0:1] = invalid_dataset_df.iloc[0:1].values
        
        invalid_dataset_df1["Status"] = "Pending"
        return invalid_dataset_df1
    else:
        return None
        
if __name__ == "__main__":
    load()
    load_dataset()