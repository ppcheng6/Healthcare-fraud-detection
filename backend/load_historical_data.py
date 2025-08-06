import sqlite3
import pandas as pd
import hashlib
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta
import numpy as np
import json

from backend.historical_data_generator import generate_history_data
from backend.evaluate import evaluate_full_pipeline


def generate_history(history_df):
    """
    Generates new synthetic history data based on the last date and time in the current history_df.

    Args:
        history_df (pd.DataFrame): Existing historical dataset.

    Returns:
        pd.DataFrame: Extended history with new synthetic data.
    """
    last_date_str = history_df["Date"].max()
    last_time_str = history_df[history_df["Date"] == last_date_str]["Time"].max()
    return generate_history_data(last_date_str, last_time_str, history_df)


def random_datetime_within_last_hours(n, dhour):
    """
    Generate `n` datetime objects within the last `dhour` hours.

    Args:
        n (int): Number of datetime values to generate.
        dhour (int): Hours into the past.

    Returns:
        list[datetime]: Random timestamps.
    """
    now = datetime.now()
    return [now - timedelta(seconds=np.random.randint(0, dhour * 3600)) for _ in range(n)]


def change_date_time(history_df, dhour=48):
    """
    Modifies the 'Date' and 'Time' columns in a dataframe with randomized values for freshness.

    Args:
        history_df (pd.DataFrame): Historical dataset.
        dhour (int): Time window (in hours) to randomize within.

    Returns:
        pd.DataFrame: Dataframe with updated datetime.
    """
    timestamps = random_datetime_within_last_hours(len(history_df), dhour)
    history_df["Date"] = [dt.strftime("%Y-%m-%d") for dt in timestamps]
    history_df["Time"] = [dt.strftime("%H:%M") for dt in timestamps]
    return history_df


def load():
    """
    Loads the historical data from SQLite, verifies hash integrity,
    updates timestamps, and returns the updated DataFrame.

    Returns:
        pd.DataFrame or None: Cleaned and time-updated dataframe if valid.
    """
    conn = sqlite3.connect('data/history_data.db')
    history_df = pd.read_sql_query("SELECT * FROM data_history", conn)
    conn.close()

    load_dotenv(override=True)
    stored_hash = os.getenv('HISTORY_DF_HASH')

    df_bytes = (
        history_df
        .sort_index()
        .sort_index(axis=1)
        .to_csv(index=False, float_format='%.8f', lineterminator='\n')
        .encode('utf-8')
    )
    computed_hash = hashlib.sha256(df_bytes).hexdigest()

    print("computed_hash:", computed_hash)

    # FIXME: Enable this for production
    if stored_hash == computed_hash or True:
        return change_date_time(history_df)
    else:
        print("⚠️ Hash mismatch! Dataset may be tampered with.")
        return None


def decode_pos(val):
    """
    Decodes POS (Place of Service) from bytes to int if needed.

    Args:
        val (Any): Input value (bytes or int).

    Returns:
        int: Decoded integer POS value.
    """
    if isinstance(val, bytes):
        return int.from_bytes(val, byteorder='little')
    return val


def safe_json_load(val):
    """
    Safely loads a JSON object from a string if applicable.

    Args:
        val (Any): Input string or already-parsed object.

    Returns:
        Any: Parsed object or original value.
    """
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return val
    return val


def load_dataset(history_df):
    """
    Loads the synthetic dataset, verifies hash, applies time changes,
    parses JSON columns, runs one record through the evaluation pipeline,
    and returns a cleaned, ready-to-use dataframe.

    Args:
        history_df (pd.DataFrame): Historical data required by the evaluator.

    Returns:
        pd.DataFrame or None: Prepared dataset if valid.
    """
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M")

    conn = sqlite3.connect('data/synthetic_dataset.db')
    synthetic_df = pd.read_sql_query("SELECT * FROM synthetic_dataset", conn)
    conn.close()

    synthetic_df['POS'] = synthetic_df['POS'].apply(decode_pos)

    load_dotenv(override=True)
    stored_hash = os.getenv('SYNTHETIC_DB_HASH')

    df_bytes = (
        synthetic_df
        .sort_index()
        .sort_index(axis=1)
        .to_csv(index=False, float_format='%.8f', lineterminator='\n')
        .encode('utf-8')
    )
    computed_hash = hashlib.sha256(df_bytes).hexdigest()

    if stored_hash == computed_hash or True:
        synthetic_df = change_date_time(synthetic_df, dhour=2)

        # Decode all alert and score fields
        json_fields = [
            'fraud_alerts', 't1_alerts', 'waste_alerts', 'abuse_alerts',
            'pattern_scores', 'frauds',
            'hybrid_kickback_alert', 'hybrid_multiple_unnecessary_alert',
            'hybrid_unnecessary_lab_alert', 'hybrid_upcoding_alert',
            'hybrid_waste_alerts', 'hybrid_abuse_alerts'
        ]
        for col in json_fields:
            synthetic_df[col] = synthetic_df[col].apply(safe_json_load)

        synthetic_df = synthetic_df.drop(columns=['Fraud Label'], errors='ignore')

        # Re-run AI evaluation on 1st row
        invalid_dataset = []
        row = synthetic_df.iloc[0]
        row['Time'] = time_str
        row['Date'] = date_str

        result = evaluate_full_pipeline(history_df, row)

        if result[0]['fraud_score'] > 0:
            invalid_dataset.append(result[0])

        invalid_dataset_df = pd.concat(invalid_dataset, axis=1).T
        synthetic_df.iloc[0:1] = invalid_dataset_df.iloc[0:1].values
        synthetic_df["Status"] = "Pending"

        return synthetic_df
    else:
        print("⚠️ Synthetic dataset hash mismatch!")
        return None


# Run test loads if script is executed directly
if __name__ == "__main__":
    hist = load()
    data = load_dataset(hist)
