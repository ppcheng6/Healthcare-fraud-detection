import pandas as pd
import random
from datetime import datetime, timedelta
from data_set import *  # Imports lists like patient_ids, provider_ids, diagnoses, services, POSs
import numpy as np

# Function to generate a random datetime within the last `dhour` hours (default 24 hours)
def random_datetime_within_last_hours(dhour=24):
    now = datetime.now()
    past_hours = now - timedelta(hours=dhour)
    # Generate a random number of seconds within the last dhour
    random_dt = past_hours + timedelta(seconds=random.randint(0, dhour*3600))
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

    POS = POSs[provider_index]

    # Generate a random timestamp within last `dhour` hours
    random_dt = random_datetime_within_last_hours(dhour=dhour)

    # Compose the record as a dictionary
    record = {
        'Patient ID': patient,
        'Provider ID': provider,
        'Date': random_dt.strftime("%Y-%m-%d"),   # Format date as string YYYY-MM-DD
        'Time': random_dt.strftime("%H:%M"),      # Format time as string HH:MM
        'POS': POS,
        'Diagnosis': diagnosis,
        'Type of service': service,
    }

    return record

# Function to generate a dataset with multiple synthetic claim records
def generate_dataset(num_clean=500, dhour=24, general=False):
    rows = []

    # Generate `num_clean` number of synthetic records
    for i in range(num_clean):
        rows.append(generate_record(dhour=dhour, general=general))

    # Convert list of records (dictionaries) to a pandas DataFrame
    history_df = pd.DataFrame(rows)
    
    # Fraud Score
    history_df["Fraud Score"] = np.random.beta(2, 5, size=len(history_df)) * 2  # per-claim fraud scores
    history_df["Alerts"] = np.random.poisson(lam=3, size=len(history_df))  # alerts
    history_df["Waste Score"] = np.random.beta(2, 3, size=len(history_df))
    history_df["Abuse Score"] = np.random.beta(1, 6, size=len(history_df))
    history_df["State"] = np.random.choice(["CA", "NY", "TX", "FL", "IL"], size=len(history_df))
   
    return history_df

# Main block to test and save dataset as CSV when this script is run directly
if __name__ == "__main__":
    # Generate 50 synthetic records with `general=True` (no provider bias)
    df = generate_dataset(num_clean=50, dhour=24, general=True)
    # Save the generated dataset to CSV in 'data' folder
    df.to_csv("data/record_claims.csv", index=False)
    print("Historical dataset saved as record_claims.csv in data folder")
