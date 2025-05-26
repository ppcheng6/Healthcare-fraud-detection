import pandas as pd
import random
from datetime import datetime, timedelta
from data_set import *  # Imports lists like patient_ids, provider_ids, diagnoses, services, locations

# Function to generate a random datetime within the last `dhour` hours (default 24 hours)
def random_datetime_within_last_hours(dhour=24):
    now = datetime.now()
    past_24_hours = now - timedelta(hours=dhour)
    # Generate a random number of seconds within the last 24 hours (86400 seconds)
    random_dt = past_24_hours + timedelta(seconds=random.randint(0, 86400))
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

    # Randomly select a diagnosis
    diagnosis = random.choice(diagnoses)
    # Pick the corresponding service for the diagnosis (assuming matching indices)
    service = services[diagnoses.index(diagnosis)]
    # Randomly select a location
    location = random.choice(locations)

    # Generate a random timestamp within last `dhour` hours
    random_dt = random_datetime_within_last_hours(dhour=dhour)

    # Compose the record as a dictionary
    record = {
        'Patient ID': patient,
        'Provider ID': provider,
        'Date': random_dt.strftime("%Y-%m-%d"),   # Format date as string YYYY-MM-DD
        'Time': random_dt.strftime("%H:%M"),      # Format time as string HH:MM
        'Location': location,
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
    df = pd.DataFrame(rows)
    return df

# Main block to test and save dataset as CSV when this script is run directly
if __name__ == "__main__":
    # Generate 50 synthetic records with `general=True` (no provider bias)
    df = generate_dataset(num_clean=50, dhour=24, general=True)
    # Save the generated dataset to CSV in 'data' folder
    df.to_csv("data/record_claims.csv", index=False)
    print("Historical dataset saved as record_claims.csv in data folder")
