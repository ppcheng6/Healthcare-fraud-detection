import pandas as pd
import random
from datetime import datetime, timedelta
from backend.data_set import *  # Static data lists
import numpy as np
from backend.evaluate import evaluate_full_pipeline
from dotenv import set_key, load_dotenv
import sqlite3
import hashlib
import os
import warnings

warnings.filterwarnings("ignore")

# === Utility ===

def random_datetime_within_last_hours(dhour=24):
    """
    Generate a random datetime within the last `dhour` hours.

    Args:
        dhour (int): Number of hours in the past to consider.

    Returns:
        datetime: Random datetime object.
    """
    now = datetime.now()
    return now - timedelta(seconds=random.randint(0, int(dhour * 3600)))


# === Claim Generation ===

def generate_record(dhour=24, general=False):
    """
    Generate a single synthetic healthcare claim.

    Args:
        dhour (int): Maximum age of record (in hours).
        general (bool): If True, pick provider randomly.

    Returns:
        dict: Synthetic claim.
    """
    patient = random.choice(patient_ids)
    
    # Biased provider choice
    r = random.random()
    if general:
        provider = random.choice(provider_ids)
    elif r < 0.3:
        provider = "D014"
    elif r < 0.45:
        provider = "H002"
    else:
        provider = random.choice(provider_ids)

    diagnosis = random.choice(diagnoses)
    service = services[diagnoses.index(diagnosis)]
    POS = random.choice(POSs)
    timestamp = random_datetime_within_last_hours(dhour)

    Referral = random.choice(Referrals) if r >= 0.35 else None
    Device = random.choice(['RPM01', 'DME01']) if r >= 0.85 else 'N/A'
    Service_Justification = 'Missing' if r >= 0.93 else 'Provided'

    return {
        'Patient ID': patient,
        'Provider ID': provider,
        'Date': timestamp.strftime("%Y-%m-%d"),
        'Time': timestamp.strftime("%H:%M"),
        'POS': POS,
        'Diagnosis': diagnosis,
        'CPT_HCPCS': service,
        'Referral': Referral,
        'Device': Device,
        'Service_Justification': Service_Justification
    }


def generate_dataset(last_date_str, last_time_str, num_clean_p=350, general=False):
    """
    Generate a DataFrame of synthetic claim records.

    Args:
        last_date_str (str): Last known date in existing dataset.
        last_time_str (str): Last known time in existing dataset.
        num_clean_p (int): Base number of records per 24h.
        general (bool): If True, randomly assign all providers.

    Returns:
        pd.DataFrame: Synthetic claim records.
    """
    try:
        last_dt = pd.to_datetime(f"{last_date_str} {last_time_str}")
    except:
        last_dt = datetime.now() - timedelta(hours=48)

    now_dt = datetime.now()
    gap_hours = (now_dt - last_dt).total_seconds() / 3600.0
    num_clean = int(num_clean_p * gap_hours / 24)

    records = [generate_record(dhour=gap_hours, general=general) for _ in range(num_clean)]
    df = pd.DataFrame(records)

    if df.empty:
        return df

    df["State"] = df["POS"]
    df["datetime"] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    df = df.sort_values('datetime').drop(columns='datetime').reset_index(drop=True)

    # Feature columns (initialize to 0)
    df[['kickback']] = 0
    df[['num_services', 'redundant', 'avg_compatibility', 'duplicate']] = 0
    df[['freq_30d', 'redundant_flag', 'overused_provider']] = 0
    df[['severity_ratio', 'scope_violation', 'age_flag']] = 0
    df[['repeat_violation', 'freq_violation', 'over_screening', 'provider_util']] = 0
    df[['visit_count', 'repeat_same_service', 'provider_util', 'high_cost_flag']] = 0
    df[["Fraud Score", "Waste Score", "Abuse Score", "Alerts"]] = 0

    return df


# === Core Generation Pipeline ===

def generate_history_data(last_date_str, last_time_str, old_history_data):
    """
    Generate and score synthetic data using full pipeline.

    Args:
        last_date_str (str): Last date in historical data.
        last_time_str (str): Last time in historical data.
        old_history_data (pd.DataFrame): Existing historical records.

    Returns:
        pd.DataFrame: Updated and evaluated history.
    """
    history_df = generate_dataset(last_date_str, last_time_str, num_clean_p=13000, general=True)
    updated = pd.concat([old_history_data, history_df], ignore_index=True) if not history_df.empty else old_history_data

    for k in range(len(old_history_data), len(updated)):
        row = updated.iloc[k]
        context_df = updated.head(k)

        result, df = evaluate_full_pipeline(context_df, row)

        df.at[df.index[k], 'State'] = updated.at[updated.index[k], 'State']
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce').dt.strftime("%Y-%m-%d")
        df = df.loc[:, ~df.columns.duplicated()]

        updated.loc[updated.index[k], :] = df.iloc[k]
        updated.loc[updated.index[k], ['Fraud Score', 'Waste Score', 'Abuse Score']] = \
            [result['fraud_score'], result['waste_score'], result['abuse_score']]

        total_alerts = len(result['fraud_alerts']) + len(result['waste_alerts']) + len(result['abuse_alerts'])
        updated.at[updated.index[k], 'Alerts'] = total_alerts

    # === Save to SQLite ===
    db_path = os.path.join("data", "history_data.db")
    conn = sqlite3.connect(db_path)
    updated.to_sql('data_history', conn, if_exists='replace', index=False)

    # === Compute & Store SHA256 ===
    df_bytes = updated.sort_index().to_csv(index=False).encode('utf-8')
    hash_digest = hashlib.sha256(df_bytes).hexdigest()

    conn.execute("""
    CREATE TABLE IF NOT EXISTS metadata (
        key TEXT PRIMARY KEY,
        value TEXT
    )""")
    conn.execute("INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)", ('sha256', hash_digest))
    conn.commit()
    conn.close()

    # Update .env
    set_key('.env', 'HISTORY_DF_HASH', hash_digest)
    load_dotenv(override=True)
    stored_hash = os.getenv('HISTORY_DF_HASH')

    if stored_hash == hash_digest:
        return updated
    return None


def generate_history(history_df):
    """
    Wrapper to generate data based on latest history.

    Args:
        history_df (pd.DataFrame): Existing dataset

    Returns:
        pd.DataFrame: Updated dataset
    """
    last_date_str = history_df["Date"].max()
    last_time_str = history_df[history_df["Date"] == last_date_str]["Time"].max()
    return generate_history_data(last_date_str, last_time_str, history_df)


# === Manual run support ===

if __name__ == "__main__":
    db_path = os.path.join("data", "history_data.db")
    conn = sqlite3.connect(db_path)
    history_df = pd.read_sql_query("SELECT * FROM data_history", conn)
    conn.close()

    history_df = generate_history(history_df)
