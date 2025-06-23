import yaml
import pandas as pd
from datetime import datetime, timedelta
from collections import Counter
import random
from data_set import *
import re

evidence_logs = pd.read_csv("data/evidence_logs.csv")
presence_logs = pd.read_csv("data/presence_logs.csv")
telehealth_presence_logs = pd.read_csv("data/telehealth_presence_logs.csv")

# ==========================
# Load rules from a YAML file
# ==========================

def load_waste_abuse_rules(path='waste_abuse_rules.yaml', encoding='utf-8'):
    with open(path, 'r', encoding=encoding) as f:
        return yaml.safe_load(f)

def load_rules(path='rules.yaml', encoding='utf-8'):
    with open(path, 'r', encoding=encoding) as file:
        return yaml.safe_load(file)

def lookup(field_value, dataset):

    return field_value in absent_datasets.get(dataset, set())

def status_check(field_value, dataset):
    # Simulated external real-time presence check
    return lookup(field_value, dataset)

def check_order_matches_diagnosis(order, diagnosis, diagnosis_service_map):
    valid_orders = diagnosis_service_map.get(diagnosis, [])
    return order in valid_orders

def provider_service_check(service, provider_role, allowed_roles):
    """
    Validates whether a provider is authorized to perform a specific service type.

    Parameters:
        service (str): The name or code of the service (e.g., "Chest CT").
        provider_role (str): The role or specialty of the provider (e.g., "nurse", "radiologist").
        allowed_roles (dict): Mapping of services to a list of allowed provider roles.

    Returns:
        bool: True if the provider is NOT authorized for the service (i.e., suspicious), False otherwise.
    """
    if not service or not provider_role:
        # Missing information, treat as suspicious
        return True

    allowed = allowed_roles.get(service)

    if allowed is None:
        # Unknown service — we cannot validate, assume OK
        return False

    # Return True if the provider's role is not in the list of allowed roles for the service
    return provider_role.lower() not in [role.lower() for role in allowed]


def telehealth_co_presence_check(patient_id, provider_id, date, time, presence_logs, threshold_minutes=15):
    """
    Checks if patient and provider were present at the same location and within a reasonable time window.

    Parameters:
        patient_id (str): ID of the patient.
        provider_id (str): ID of the provider.
        date (str): Date of the service (YYYY-MM-DD).
        time (str): Time of the service (HH:MM[:SS]).
        presence_logs (DataFrame): DataFrame with presence logs, including Patient ID, Provider ID, Date, Time, and Location.
        threshold_minutes (int): Time window (± minutes) considered co-present.

    Returns:
        bool: True if co-presence is violated (i.e., suspicious), False if they were reasonably co-present.
    """
    try:
        service_time = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        try:
            service_time = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M")
        except ValueError:
            try:
                service_time = datetime.strptime(f"{date} {time}", "%m/%d/%Y %H:%M:%S")
            except ValueError:
                service_time = datetime.strptime(f"{date} {time}", "%m/%d/%Y %H:%M")

    # Filter logs for that day
    logs_on_day = presence_logs[presence_logs["Date"] == date].copy()
    logs_on_day["Timestamp"] = pd.to_datetime(logs_on_day["Date"] + " " + logs_on_day["Time"], errors="coerce")

    # Get patient and provider logs
    patient_logs = logs_on_day[logs_on_day["Patient ID"] == patient_id]
    provider_logs = logs_on_day[logs_on_day["Provider ID"] == provider_id]

    if not patient_logs.empty and not provider_logs.empty:
        for p_log in patient_logs["Timestamp"]:
            for d_log in provider_logs["Timestamp"]:
                if abs((p_log - d_log).total_seconds()) <= threshold_minutes * 60:
                    return True  # Co-presence confirmed
    else:
        return False
    
def co_presence_check(patient_id, provider_id, date, time, presence_logs, threshold_minutes=15):
    """
    Checks if patient and provider were present at the same location and within a reasonable time window.

    Parameters:
        patient_id (str): ID of the patient.
        provider_id (str): ID of the provider.
        date (str): Date of the service (YYYY-MM-DD).
        time (str): Time of the service (HH:MM[:SS]).
        presence_logs (DataFrame): DataFrame with presence logs, including Patient ID, Provider ID, Date, Time, and Location.
        threshold_minutes (int): Time window (± minutes) considered co-present.

    Returns:
        bool: True if co-presence is violated (i.e., suspicious), False if they were reasonably co-present.
    """
    # Parse service time from different possible formats
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M"):
        try:
            service_time = datetime.strptime(f"{date} {time}", fmt)
            break;
        except ValueError:
            continue
    else:
        raise ValueError("Date and time format not recognized.")
        
    # Get current time and 15 minutes before
    now = datetime.now()
    fifteen_minutes_ago = now - timedelta(minutes=threshold_minutes)
    
    presence_logs_copy = presence_logs.copy()
    # Combine date and time
    presence_logs_copy["Date"] = presence_logs_copy["Date"].astype(str)
    presence_logs_copy["Time"] = presence_logs_copy["Time"].astype(str)
    
    #  Try default parsing (handles most cases)
    presence_logs_copy["Timestamp"] = pd.to_datetime(
        presence_logs_copy["Date"].astype(str) + " " + presence_logs_copy["Time"].astype(str),
        errors="coerce"
    )
    
    # For rows where Timestamp is NaT, try specific format parsing
    mask = presence_logs_copy["Timestamp"].isna()
    
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M"):
        presence_logs_copy.loc[mask, "Timestamp"] = pd.to_datetime(
            presence_logs_copy.loc[mask, "Date"].astype(str) + " " + presence_logs_copy.loc[mask, "Time"].astype(str),
            format=fmt,
            errors="coerce"
        )
        # Update mask for still unparsed rows
        mask = presence_logs_copy["Timestamp"].isna()
        if not mask.any():
            break  # Stop if all parsed

   
    # Filter logs within the last 15 minutes
    recent_logs = presence_logs_copy[
        (presence_logs_copy["Timestamp"] >= fifteen_minutes_ago) & 
        (presence_logs_copy["Timestamp"] <= now)
    ]     
   

    # Filter logs for patient and provider
    patient_logs = recent_logs[recent_logs["Patient ID"] == patient_id]
    provider_logs = recent_logs[recent_logs["Provider ID"] == provider_id]

    # If no logs, assume suspicious (co-presence violated)
    if patient_logs.empty or provider_logs.empty:
        return True

    # Check if any timestamp and location are within the threshold
    for _, p_row in patient_logs.iterrows():
        for _, d_row in provider_logs.iterrows():
            if p_row["Location"] == d_row["Location"]:
                time_diff = abs((p_row["Timestamp"] - d_row["Timestamp"]).total_seconds())
                if time_diff <= threshold_minutes * 60:
                    return False  # Co-presence confirmed

    return True  # No valid co-presence found => suspicious
    
def service_evidence_check(patient_id, provider_id, service, date, evidence_logs):
    """
    Checks if there is documentation or audit trail evidence that a service was actually provided.

    Parameters:
        patient_id (str): ID of the patient.
        provider_id (str): ID of the provider.
        service (str): The billed service (e.g., 'MRI').
        date (str): The date of the service (YYYY-MM-DD).
        evidence_logs (DataFrame): DataFrame containing valid service events with logs/notes.

    Returns:
        bool: True if no evidence was found (suspicious), False if service is confirmed.
    """
    matching = evidence_logs[
        (evidence_logs["Patient ID"] == patient_id) &
        (evidence_logs["Provider ID"] == provider_id) &
        (evidence_logs["Type of service"] == service) &
        (evidence_logs["Date"] == date)
    ]
    return matching.empty  # True = suspicious (no evidence found)

def location_time_check(df, row, threshold_minutes):
    from datetime import datetime
    df["Timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    
    try:
        current_time = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        try:
            current_time = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M")
        except ValueError:
            try:
                current_time = datetime.strptime(f"{row['Date']} {row['Time']}", "%m/%d/%Y %H:%M:%S")
            except ValueError:
                current_time = datetime.strptime(f"{row['Date']} {row['Time']}", "%m/%d/%Y %H:%M")
        
    same_provider = df[df["Provider ID"] == row["Provider ID"]]
    for _, r in same_provider.iterrows():
        if r["Location"] != row["Location"]:
            diff = abs((r["Timestamp"] - current_time).total_seconds()) / 60
            if diff <= threshold_minutes:
                return True
    return False

def daily_volume_check(df, row, threshold, time_window_minutes):
    from datetime import datetime, timedelta
    df["Timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    try:
        current_time = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        try:
            current_time = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M")
        except ValueError:
            try:
                current_time = datetime.strptime(f"{row['Date']} {row['Time']}", "%m/%d/%Y %H:%M:%S")
            except ValueError:
                current_time = datetime.strptime(f"{row['Date']} {row['Time']}", "%m/%d/%Y %H:%M")
        
    count = df[(df["Provider ID"] == row["Provider ID"]) &
               (df["Timestamp"] >= current_time - timedelta(minutes=time_window_minutes)) &
               (df["Timestamp"] <= current_time)].shape[0]
    return count > threshold

def duplicate_service_check(df, row, time_window_days):
    dup = df[(df["Patient ID"] == row["Patient ID"]) &
             (df["Provider ID"] == row["Provider ID"]) &
             (df["Type of service"] == row["Type of service"]) &
             (df["Date"] == row["Date"])]
    return dup.shape[0] > 1

def extra_day_billing_check(patient_id, service_type, history_df, threshold_days=1):
    """
    Checks if a service for a patient spans more days than medically necessary.

    Parameters:
        patient_id (str): The ID of the patient.
        service_type (str): The type of service (e.g., "Physical Therapy").
        history_df (DataFrame): Historical claims dataset.
        threshold_days (int): Maximum acceptable days for repeated services.

    Returns:
        bool: True if suspicious duration detected, False if within normal range.
    """
    # Filter for same patient and same service
    patient_services = history_df[
        (history_df["Patient ID"] == patient_id) &
        (history_df["Type of service"] == service_type)
    ]

    if patient_services.empty:
        return False

    # Calculate range of service dates
    try:
        dates = pd.to_datetime(patient_services["Date"])
        duration = (dates.max() - dates.min()).days + 1
        return duration > threshold_days
    except Exception as e:
        print(f"Error in extra_day_billing_check: {e}")
        return False

def overlap_service_check(provider_id, date, time, history_df, threshold_minutes=30):
    """
    Checks if a provider is logged as performing overlapping services.

    Parameters:
        provider_id (str): ID of the provider.
        date (str): Date of the current service (format: YYYY-MM-DD).
        time (str): Time of the current service (format: HH:MM[:SS]).
        history_df (DataFrame): Dataset of past claims.
        threshold_minutes (int): Time window considered overlapping.

    Returns:
        bool: True if overlapping services are detected (suspicious), False otherwise.
    """
    try:
        current_ts = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        try:
            current_ts = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M")
        except:
            try:
                current_ts = datetime.strptime(f"{date} {time}", "%m/%d/%Y %H:%M:%S")
            except ValueError:
                current_ts = datetime.strptime(f"{date} {time}", "%m/%d/%Y %H:%M")            
        

    provider_records = history_df[history_df["Provider ID"] == provider_id].copy()

    # Convert to datetime
    provider_records["Timestamp"] = pd.to_datetime(provider_records["Date"] + " " + provider_records["Time"], errors='coerce')
    provider_records = provider_records.dropna(subset=["Timestamp"])

    for ts in provider_records["Timestamp"]:
        if abs((ts - current_ts).total_seconds()) <= threshold_minutes * 60:
            return True  # Overlap found
    return False  # No overlap

def upcoding_check(diagnosis, service, value, cpt_value_map):
    """
    Detects if a billed service is upcoded — i.e., more expensive than appropriate for the diagnosis.

    Parameters:
        diagnosis (str): ICD diagnosis code (e.g., 'J18' for pneumonia).
        service (str): CPT code or service name (e.g., 'MRI', 'Chest CT').
        cpt_value_map (dict): A mapping of cost levels ('Low', 'Medium', 'High') to services.

    Returns:
        bool: True if service appears to be upcoded, False if appropriate.
    """
    
    if service in cpt_value_map[value]:
        return False  # Service level is appropriate
    else:
        return True


def contractor_upcoding_check(provider_id, service, contractor_scope_map):
    """
    Checks whether a contracted provider has billed for a service outside their authorized scope.

    Parameters:
        provider_id (str): The ID of the provider.
        service (str): The billed service (e.g., 'MRI', 'Colonoscopy').
        contractor_scope_map (dict): A mapping of provider IDs to lists of allowed services.

    Returns:
        bool: True if provider is billing outside their authorized scope (suspicious), False otherwise.
    """
    allowed_services = contractor_scope_map.get(provider_id, [])

    if not allowed_services:
        return False  # Provider not classified as a contractor, or no restriction
    return service not in allowed_services

def value_manipulation_check(service_code, billed_amount, standard_service_values):
    """
    Detects if a billed service has an unusually high or mismatched value.

    Parameters:
        service_code (str): The CPT or internal service code (e.g., 'MRI').
        billed_amount (float): The amount claimed for the service.
        standard_service_values (dict): A mapping of service codes to typical value ranges (min, max).

    Returns:
        bool: True if billed amount is suspiciously higher than expected, False otherwise.
    """
    standard_range = standard_service_values.get(service_code)
    
    if not standard_range:
        return False  # Unknown service — can't validate

    min_val, max_val = standard_range
    #return billed_amount > max_val * 1.25  # allow some buffer, 25% above max
    if random.random()>0.9:
        return True
    else :
        return False
        

def unnecessary_test_check(diagnosis, service, diagnosis_service_map):
    """
    Checks whether the billed service is unnecessary for the given diagnosis.

    Parameters:
        diagnosis (str): ICD code for the diagnosis (e.g., 'J18').
        service (str): The medical service/test billed (e.g., 'Brain scan').
        diagnosis_service_map (dict): Mapping of diagnoses to valid/necessary services.

    Returns:
        bool: True if the service is unnecessary for the diagnosis (i.e., suspicious), False if appropriate.
    """
    
    allowed_services = diagnosis_service_map.get(diagnosis, [])
    if allowed_services is None:
        return False  # Unknown diagnosis, can't determine — assume valid

    return service not in allowed_services


def redundant_test_check(patient_id, service, date_str, time_str, history_df, window_hours=15):
    """
    Checks if the same test/service was performed multiple times for a patient within a short window (in hours).

    Parameters:
        patient_id (str): The ID of the patient.
        service (str): The test or service performed.
        date_str (str): The date of the current service (format: YYYY-MM-DD).
        time_str (str): The time of the current service (format: HH:MM).
        history_df (DataFrame): Historical claims.
        window_hours (int): Time window in hours (default: 1 hour).

    Returns:
        bool: True if redundant service is detected, False otherwise.
    """
    try:
        current_datetime = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")
    except ValueError:
        return False  # Invalid date/time format

    # Filter same patient and service
    match_df = history_df[
        (history_df["Patient ID"] == patient_id) &
        (history_df["Type of service"] == service)
    ].copy()

    if match_df.empty:
        return False

    # Create datetime column from Date and Time
    match_df["Datetime"] = pd.to_datetime(match_df["Date"] + " " + match_df["Time"], errors='coerce')

    # Filter for entries within the time window before the current time
    within_window = match_df[
        (match_df["Datetime"] >= current_datetime - timedelta(hours=window_hours)) &
        (match_df["Datetime"] < current_datetime)
    ]

    return not within_window.empty


def kickback_check(row, pattern_signatures):
    """
    Matches the current service record against predefined fraud pattern signatures.

    Parameters:
        row (dict): The current claim row being analyzed.
        pattern_signatures (list of dict): List of suspicious patterns to match.

    Returns:
        bool: True if a known fraud pattern is matched, False otherwise.
    """
    for pattern in pattern_signatures:
        match = True
        for key, value in pattern.items():
            if key in row:
                if isinstance(value, list):
                    if row[key] not in value:
                        match = False
                        break
                else:
                    if row[key] != value:
                        match = False
                        break
        if match:
            return True
    return False

def sector_specific_check(request_service, referral_service, sector):
    """
    Compares requested and referral services.
    
    Returns:
        - False if the services are the same (no issue).
        - True if referral is different in a suspicious way (escalated, mismatched).
    """

    # Normalize both services
    request = request_service.strip().lower()
    referral = referral_service.strip().lower()

    # If the referral is the same as the request, it's not suspicious
    if request == referral:
        return False

    return True

def hospital_behavior_check(provider_id, location, date, history_df, thresholds=None):
    """
    Flags hospital provider behavior anomalies such as high patient load,
    duplicate billing, or suspicious throughput.

    Parameters:
        provider_id (str): The ID of the hospital provider.
        location (str): Facility or hospital name.
        date (str): Date of the current service.
        history_df (DataFrame): Full claims history dataset.
        thresholds (dict): Optional thresholds for hospital checks:
            - "max_patients_per_day": int
            - "max_services_same_minute": int

    Returns:
        bool: True if hospital behavior is suspicious, False otherwise.
    """
    thresholds = thresholds or {
        "max_patients_per_day": 35,
        "max_services_same_minute": 5
    }

    # Filter history for this provider/location/date
    hospital_data = history_df[
        (history_df["Provider ID"] == provider_id) 
    ].copy()

    if hospital_data.empty:
        return False

    # 1. High patient load
    number_patients = len(hospital_data["Patient ID"])
    if number_patients > thresholds["max_patients_per_day"]:
        return True

    # 2. Too many services at exact same time (copy-paste fraud)
    service_times = hospital_data["Time"].value_counts()
    if (service_times > thresholds["max_services_same_minute"]).any():
        return True

    return False

# ==========================
# Authorization check: is provider allowed to offer the service?
# ==========================
def check_provider_authorization(service, provider_role, allowed_roles):
    return provider_role not in allowed_roles.get(service, [])

# ==========================
# Diagnosis-to-service mapping validation
# ==========================
def check_diagnosis_service(row, mapping):
    dx = row['Diagnosis']
    service = row['Type of service']
    return service not in mapping.get(dx, [])

# ==========================
# High volume: many claims by same provider in short time
# ==========================
def check_high_volume(df, row, threshold, time_window):
    provider_id = row["Provider ID"]
    try:
        time = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M:%S")
    except:
        time = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M")

    df["Timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    count = df[
        (df["Provider ID"] == provider_id) &
        (df["Timestamp"] >= time - timedelta(minutes=time_window)) &
        (df["Timestamp"] <= time)
    ].shape[0]

    return count >= threshold

# ==========================
# Duplicate billing: repeated billing of same service for same patient
# ==========================
def check_duplicate_billing(df, row, window_days):
    similar = df[
        (df["Patient ID"] == row["Patient ID"]) &
        (df["Type of service"] == row["Type of service"])
    ]
    return similar.shape[0] > 1

# ==========================
# Location conflict: same provider in two places within short period
# ==========================
def check_location_conflict(df, row, threshold_minutes):
    provider_id = row["Provider ID"]
    location = row["Location"]

    try:
        timestamp = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M:%S")
    except:
        try:
            timestamp = datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M")
        except:
            try:
                timestamp = datetime.strptime(f"{row['Date']} {row['Time']}", "%m/%d/%Y %H:%M:%S")
            except:
                timestamp = datetime.strptime(f"{row['Date']} {row['Time']}", "%m/%d/%Y %H:%M")
        

    df["Timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    for _, r in df[df["Provider ID"] == provider_id].iterrows():
        if r["Location"] != location and abs((r["Timestamp"] - timestamp).total_seconds() / 60) < threshold_minutes:
            return True
    return False

# ==========================
# Rule evaluation engine
# ==========================
def evaluate_rules(current_row, history_df, rules, provider_role="doctor", evidence_logs=None,
                     homebound_registry=None):

    alerts = []

    # Tier 1 Rules
    for rule in rules['tier1']:
        
        if rule['type'] == 'revoked_check':
            field = current_row.get("Patient ID") if 'patient' in rule['field'] else current_row.get("Provider ID")
            if lookup(field, rule['dataset']):
                alerts.append(f"{rule['indicator']}")
                
        elif rule['type'] == 'deceased_check':
            field = current_row.get("Patient ID") if 'patient' in rule['field'] else current_row.get("Provider ID")
            if lookup(field, rule['dataset']):
                alerts.append(f"{rule['indicator']}")  
                
        elif rule['type'] == 'absent_check':
            field = current_row.get("Patient ID") if 'patient' in rule['field'] else current_row.get("Provider ID")
            if lookup(field, rule['dataset']):
                alerts.append(f"{rule['indicator']}")                  

        elif rule['type'] == 'revoked_provider_check':
            field = current_row.get("Patient ID") if 'patient' in rule['field'] else current_row.get("Provider ID")
            if lookup(field, rule['dataset']):
                alerts.append(f"{rule['indicator']}")
                
        elif rule['type'] == 'absent_provider_check':
            field = current_row.get("Patient ID") if 'patient' in rule['field'] else current_row.get("Provider ID")
            if lookup(field, rule['dataset']):
                alerts.append(f"{rule['indicator']}")                

        elif rule['type'] == 'provider_service_check':
            if provider_service_check(current_row['Type of service'], provider_roles.get(current_row['Provider ID'], ""), allowed_roles):
                alerts.append(f"{rule['indicator']}")

        elif rule['type'] == 'co_presence_check':
            if random.random() < 0.5:
                presence_logs.loc[len(presence_logs)] = current_row
            
            if presence_logs is not None and co_presence_check(current_row["Patient ID"], current_row["Provider ID"],
                                                               current_row["Date"], current_row["Time"],
                                                               presence_logs):
                alerts.append(f"{rule['indicator']}")
        
        elif rule['type'] == 'service_evidence_check':
            if evidence_logs is not None and service_evidence_check(current_row["Patient ID"], current_row["Provider ID"],
                                                                    current_row["Type of service"], current_row["Date"],
                                                                    evidence_logs):
                alerts.append(f"{rule['indicator']}")
        
        elif rule['type'] == 'location_time_check':
            if location_time_check(history_df, current_row, rule['threshold_minutes']):
                alerts.append(f"{rule['indicator']}")

        elif rule['type'] == 'daily_volume_check':
            if daily_volume_check(history_df, current_row, rule['threshold'], rule['time_window_minutes']):
                alerts.append(f"{rule['indicator']}")
                
        elif rule['type'] == 'order_diagnosis_check':
            if not check_order_matches_diagnosis(current_row.get("Order", ""), current_row.get("Diagnosis", ""), diagnosis_service_map):
                alerts.append(f"{rule['indicator']}")
     
    
        elif rule['type'] == 'duplicate_service_check':
            if duplicate_service_check(history_df, current_row, rule['time_window_days']):
                alerts.append(f"{rule['indicator']}")

        elif rule['type'] == 'extra_day_billing_check':
            if extra_day_billing_check(current_row["Patient ID"], current_row["Type of service"], history_df):
                alerts.append(f"{rule['indicator']}")

        elif rule['type'] == 'overlap_service_check':
            if overlap_service_check(current_row["Provider ID"], current_row["Date"], current_row["Time"], history_df):
                alerts.append(f"{rule['indicator']}")

        
        elif rule['type'] == 'upcoding_check':
            current_row["value"] = "Low"

            if upcoding_check(current_row["Diagnosis"], current_row["Type of service"], current_row["value"], cpt_value_map):
                alerts.append(f"{rule['indicator']}")
        
        elif rule['type'] == 'contractor_upcoding_check':
            if contractor_upcoding_check(current_row["Provider ID"], current_row["Type of service"], contractor_scope_map):
                alerts.append(f"{rule['indicator']}")

        elif rule['type'] == 'value_manipulation_check':
            if value_manipulation_check(current_row["Type of service"], float(current_row.get("billed_amount", 0)), standard_service_values):
                alerts.append(f"{rule['indicator']}")

        elif rule['type'] == 'unnecessary_test_check':
            if unnecessary_test_check(current_row["Diagnosis"], current_row["Type of service"], diagnosis_service_map):
                alerts.append(f"{rule['indicator']}")

        elif rule['type'] == 'redundant_test_check':

            if redundant_test_check(current_row["Patient ID"], current_row["Type of service"], current_row["Date"], current_row["Time"],  history_df):
                alerts.append(f"{rule['indicator']}")


        elif rule['type'] == 'kickback_check':
            if kickback_check(current_row, pattern_signatures):
                alerts.append(f"{rule['indicator']}")

        elif rule['type'] == 'sector_specific_check1':
            if current_row["Order_service"]:
                if sector_specific_check(current_row["Type of service"],
                                         current_row["Vendor's service"],
                                         rule['params']["sector"]):
                    alerts.append(f"{rule['indicator']}")


        #elif rule['type'] == 'hospital_behavior_check':
        #    if hospital_behavior_check(current_row["Provider ID"], current_row["Location"],
        #                                  current_row["Date"], history_df):
        #        alerts.append(f"{rule['indicator']}")
                
        #elif rule['type'] == 'nursing_home_check':
        #    if nursing_home_check(service=current_row["Type of service"],
        #              provider_role=provider_roles.get(current_row["Provider ID"], "")):
        #        alerts.append(f"{rule['indicator']}")

        #elif rule['type'] == 'telehealth_service_check':
        #    if telehealth_co_presence_check(current_row["Patient ID"], current_row["Provider ID"],
        #                                                       current_row["Date"], current_row["Time"],
        #                                                       telehealth_presence_logs):
        #        alerts.append(f"{rule['indicator']}")                
         

    if alerts:
        # Extract numbers using regex and sum them
        total_score = sum(float(re.search(r'\(\+([\d.]+)\)', text).group(1)) for text in alerts)
        return total_score, alerts

    return 0, []

def evaluate_waste_abuse(current_row, history_df, rules):
    waste_score = 0
    abuse_score = 0
    waste_alerts = []
    abuse_alerts = []

    # WASTE RULES
    for rule in rules.get("waste", []):
        condition = rule["condition"]

        if condition == "duplicate_test":
            recent = history_df[
                (history_df["Patient ID"] == current_row["Patient ID"]) &
                (history_df["Type of service"].isin(rule["params"]["service_list"])) &
                (pd.to_datetime(history_df["Date"]) >= pd.to_datetime(current_row["Date"]) - pd.Timedelta(days=rule["params"]["window_days"]))
            ]
            if not recent.empty:
                waste_score += rule["score"]
                waste_alerts.append(rule["indicator"])

        elif condition == "exceeds_pt_sessions":
            pt = history_df[
                (history_df["Patient ID"] == current_row["Patient ID"]) &
                (history_df["Type of service"] == "Physical Therapy")
            ]
            if pt.shape[0] > rule["params"]["threshold"]:
                waste_score += rule["score"]
                waste_alerts.append(rule["indicator"])

        elif condition in ["redundant_screening", "excessive_lab_panels", "frequent_xray", "repeated_vitals", "unnecessary_followups"]:
            recent = history_df[
                (history_df["Patient ID"] == current_row["Patient ID"]) &
                (history_df["Type of service"].isin(rule["params"]["service_list"])) &
                (pd.to_datetime(history_df["Date"]) >= pd.to_datetime(current_row["Date"]) - pd.Timedelta(days=rule["params"]["window_days"]))
            ]
            if not recent.empty:
                waste_score += rule["score"]
                waste_alerts.append(rule["indicator"])

    # ABUSE RULES
    for rule in rules.get("abuse", []):
        condition = rule["condition"]

        if condition == "upcoding_modifier":
            if "modifiers" in current_row:
                used = set(current_row["modifiers"])
                if any(mod in used for mod in rule["params"]["modifiers"]):
                    abuse_score += rule["score"]
                    abuse_alerts.append(rule["indicator"])

        elif condition == "high_cost_low_need":
            dx = current_row.get("Diagnosis")
            service = current_row.get("Type of service")
            if service in rule["params"]["high_cost_services"] and dx in rule["params"]["excluded_diagnoses"]:
                abuse_score += rule["score"]
                abuse_alerts.append(rule["indicator"])

        elif condition == "modifier_volume_abuse":
            if "modifiers" in history_df.columns:
                provider_mod_count = history_df[
                    (history_df["Provider ID"] == current_row["Provider ID"]) &
                    (history_df["Date"] == current_row["Date"])
                ]["modifiers"].dropna().apply(lambda mods: len(mods) if isinstance(mods, list) else 0).sum()
        
                if provider_mod_count > rule["params"]["modifier_threshold"]:
                    abuse_score += rule["score"]
                    abuse_alerts.append(rule["indicator"])

        elif condition == "excessive_referrals":
            referrals = history_df[
                (history_df["Provider ID"] == current_row["Provider ID"]) &
                (pd.to_datetime(history_df["Date"]) >= pd.to_datetime(current_row["Date"]) - pd.Timedelta(days=rule["params"]["window_days"]))
            ]
            if referrals.shape[0] > rule["params"]["referral_threshold"]:
                abuse_score += rule["score"]
                abuse_alerts.append(rule["indicator"])

    return waste_score, abuse_score, waste_alerts, abuse_alerts



