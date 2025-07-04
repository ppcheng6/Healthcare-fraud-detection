import sqlite3
import pandas as pd
import hashlib
from dotenv import load_dotenv
import os
from datetime import datetime
from historical_data_generator import generate_history_data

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

def load():
    # ---------------------------
    # Load DataFrame from SQLite
    # ---------------------------
    conn = sqlite3.connect('data/history_data.db')
    history_df = pd.read_sql_query("SELECT * FROM data_history", conn)
    conn.close()
    
    history_df = generate_history(history_df)
    
    # ---------------------------
    # Load stored SHA-256 from .env
    # ---------------------------
    load_dotenv(override=True)
    stored_hash = os.getenv('HISTORY_DF_HASH')
        
    # ---------------------------
    # Compute hash again
    # ---------------------------
    df_bytes = history_df.sort_index().to_csv(index=False).encode('utf-8')
    computed_hash = hashlib.sha256(df_bytes).hexdigest()
           
    # ---------------------------
    # Compare and verify
    # ---------------------------
    if stored_hash == computed_hash:
        return history_df
    else:
        return None
        
if __name__ == "__main__":
    load()