import sqlite3
import pandas as pd
import hashlib
import os
from datetime import datetime, timedelta
from dotenv import load_dotenv
from backend.load_historical_data import load
from backend.evaluate import evaluate_full_pipeline
import json

history_df = load()

# ============================
# CONFIG
# ============================
DB_PATH = "data/synthetic_dataset.db"
CSV_FILES = {
    "synthetic_dataset": "data/test_data2.csv",
}

if os.path.exists(DB_PATH):
    os.remove(DB_PATH)
    print(f"Deleted existing database at {DB_PATH}")
else:
    print("No existing database found.")

# ============================
# UTILS
# ============================
def compute_sha256(file_path):
    """Compute SHA-256 hash of a file"""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def load_dataset(history_df, synthetic_df):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M")
          
    # ---------------------------
    # Compare and verify
    # ---------------------------

    dataset = []

    for i in range(len(synthetic_df)):
     
        row = synthetic_df.iloc[i]
        row['Time'] = time_str
        row['Date'] = date_str
        
        result = evaluate_full_pipeline(history_df, row)
        
        dataset.append(result[0])

    dataset_df = pd.concat(dataset, axis=1).T
    return dataset_df

def serialize_lists_dicts(df, columns):
    for col in columns:
        df[col] = df[col].apply(lambda x: json.dumps(x) if isinstance(x, (list, dict)) else x)
    return df    

# ============================
# MAIN MIGRATION FUNCTION
# ============================
def migrate_csv_to_sqlite():
    """Load CSV files into SQLite and print new SHA-256 signatures"""
    if not os.path.exists("data"):
        os.makedirs("data")

    conn = sqlite3.connect(DB_PATH)
    print(f"🔗 Connected to SQLite DB at {DB_PATH}\n")

    for table_name, csv_file in CSV_FILES.items():
        if not os.path.exists(csv_file):
            print(f"⚠️  File not found: {csv_file}. Skipping.")
            continue

        print(f"📄 Loading: {csv_file}")

        try:
            df = pd.read_csv(csv_file)
            df = df.dropna(how='all')
           
            df = load_dataset(history_df, df)
            
            # Specify columns
            columns_to_serialize = ['fraud_alerts', 't1_alerts', 'waste_alerts', 'abuse_alerts', 'pattern_scores', 'frauds',
                                    'hybrid_kickback_alert', 'hybrid_multiple_unnecessary_alert', 'hybrid_unnecessary_lab_alert',
                                    'hybrid_upcoding_alert', 'hybrid_waste_alerts', 'hybrid_abuse_alerts']
            
            # Serialize and store
            df = serialize_lists_dicts(df, columns_to_serialize)
            df.to_sql(table_name, conn, if_exists="replace", index=False)
                     
            print(f"✅ Imported {len(df)} rows into `{table_name}`")

            # CSV signature
            csv_hash = compute_sha256(csv_file)
            print(f"   📑 {csv_file} SHA-256: {csv_hash}")

        except Exception as e:
            print(f"❌ Failed to load {csv_file}: {e}")

    conn.commit()
    conn.close()
    print(f"\n🎉 All CSVs migrated to {DB_PATH}")

    # Compute new DB hash
    SYNTHETIC_DB_HASH = compute_sha256(DB_PATH)
    print("\n🔑 --- DATABASE SIGNATURE ---")
    print(f"DB_SIG={SYNTHETIC_DB_HASH}")
    

# ============================
# ENTRY POINT
# ============================
if __name__ == "__main__":
    migrate_csv_to_sqlite()
