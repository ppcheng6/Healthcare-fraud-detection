import yaml
import pandas as pd
from datetime import datetime, timedelta
from collections import Counter
import random
import numpy as np
import re
import warnings
import time
import joblib
from sklearn.preprocessing import LabelEncoder
from backend.data_set import *
from backend.load_ai_models import MODELS


# ==========================
# Load rules from a YAML file
# ==========================

def timed(func):
    """
    A decorator that measures and prints the execution time of the wrapped function.

    Useful for profiling and identifying performance bottlenecks during runtime.

    Args:
        func (callable): The function to wrap and time.

    Returns:
        callable: A wrapped version of the original function that prints its runtime when called.

    Example:
        @timed
        def process_data():
            ...

        # Output:
        # [TIMER] process_data took 0.002341 seconds
    """

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[TIMER] {func.__name__} took {elapsed:.6f} seconds")
        return result
    return wrapper

def load_waste_abuse_rules(path='backend/waste_abuse_rules.yaml', encoding='utf-8'):
    """
    Loads waste and abuse rules from a YAML file.
    
    Args:
        path (str): Path to the YAML file.
        encoding (str): File encoding.
    
    Returns:
        dict: Parsed rules.
    """

    with open(path, 'r', encoding=encoding) as f:
        return yaml.safe_load(f)

def load_rules(path='backend/rules.yaml', encoding='utf-8'):
    """
    Loads full rule definitions from a YAML file and validates presence of 'tier1' rules.
    
    Args:
        path (str): File path to rules.yaml.
        encoding (str): File encoding.
    
    Returns:
        dict: Parsed rule configuration.
    
    Raises:
        ValueError: If 'tier1' section is missing from the file.
    """

    with open(path, 'r', encoding=encoding) as file:
        rules = yaml.safe_load(file)
    if 'tier1' not in rules:
        raise ValueError(f"[ERROR] Missing 'tier1' in {path}")
    return rules

# ================================
# Common Helpers
# ================================
SCORE_RE = re.compile(r'\(\+([\d.]+)\)')


def lookup(field_value, dataset):
    return field_value in absent_datasets.get(dataset, set())

def parse_datetime(date_str, time_str):
    formats = ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M"]
    for fmt in formats:
        try:
            return datetime.strptime(f"{date_str} {time_str}", fmt)
        except:
            continue
    return None

def preprocess_history_df(df):
    """
    Ensure a Timestamp column exists for faster repeated time checks.
    """
    if "Timestamp" not in df.columns:
        df = df.copy()
        df["Timestamp"] = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"])
    return df

# ================================
# Checks
# ================================
@timed
def check_order_matches_diagnosis(order, diagnosis, diagnosis_service_map):
    valid_orders = diagnosis_service_map.get(diagnosis, [])
    return order in valid_orders

@timed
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
        # Missing information, we cannot validate
        return False

    allowed = allowed_roles.get(service)

    if allowed is None:
        # Unknown service — we cannot validate, assume OK
        return False

    # Return True if the provider's role is not in the list of allowed roles for the service
    return provider_role.lower() not in [role.lower() for role in allowed]

@timed    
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
    if presence_logs.empty:
        return False
    ts = parse_datetime(date, time)
    if not ts:
        return False
    logs = presence_logs[presence_logs["Date"] == date].copy()
    logs["Timestamp"] = pd.to_datetime(logs["Date"] + " " + logs["Time"], errors="coerce")
    patient_logs = logs[logs["Patient ID"] == patient_id]
    provider_logs = logs[logs["Provider ID"] == provider_id]
    if patient_logs.empty or provider_logs.empty:
        return False
    
    diffs = abs(patient_logs["Timestamp"].values[:, None] - provider_logs["Timestamp"].values)
    mins = (diffs / np.timedelta64(1, 's')) / 60
    return not (mins <= threshold_minutes).any()

@timed    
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
        (evidence_logs["CPT_HCPCS"] == service) &
        (evidence_logs["Date"] == date)
    ]
    return matching.empty  # True = suspicious (no evidence found)

@timed
def location_time_check(df, row, threshold_minutes):

    df = df.copy()
    df.loc[:, "Timestamp"] = pd.to_datetime(df["Date"].astype(str) + " " + df["Time"])

    
    current_time = parse_datetime(row['Date'], row['Time'])
       
    same_provider = df[df["Provider ID"] == row["Provider ID"]]
    for _, r in same_provider.iterrows():
        row_pos = row.get("POS", None)
        r_pos = r.get("POS", None)
        
        if row_pos and r_pos and r_pos != row_pos:
            diff = abs((r["Timestamp"] - current_time).total_seconds()) / 60
            if diff <= threshold_minutes:
                return True
    return False

@timed
def daily_volume_check(df, row, threshold, time_window_minutes):

    """
    Uses precomputed Timestamp for efficiency.
    """
    ts = parse_datetime(row['Date'], row['Time'])
    if not ts:
        return False

    same_provider = df[df["Provider ID"] == row["Provider ID"]]
    within_window = same_provider[
        (same_provider["Timestamp"] >= ts - pd.Timedelta(minutes=time_window_minutes)) &
        (same_provider["Timestamp"] <= ts)
    ]
    return len(within_window) > threshold

@timed
def duplicate_service_check(df, row, time_window_days):
    dup = df[(df["Patient ID"] == row["Patient ID"]) &
             (df["Provider ID"] == row["Provider ID"]) &
             (df["CPT_HCPCS"] == row["CPT_HCPCS"]) &
             (df["Date"] == row["Date"])]
    return dup.shape[0] > 0

@timed
def extra_day_billing_check(patient_id, service_type, history_df, threshold_days=1):
    """
    Checks if a service for a patient spans more days than medically necessary.

    Parameters:
        patient_id (str): The ID of the patient.
        service_type (str): The CPT_HCPCS (e.g., "Physical Therapy").
        history_df (DataFrame): Historical claims dataset.
        threshold_days (int): Maximum acceptable days for repeated services.

    Returns:
        bool: True if suspicious duration detected, False if within normal range.
    """
    # Filter for same patient and same service
    patient_services = history_df[
        (history_df["Patient ID"] == patient_id) &
        (history_df["CPT_HCPCS"] == service_type)
    ]

    if patient_services.empty:
        return False

    # Calculate range of service dates
    try:
        dates = pd.to_datetime(patient_services["Date"])
        duration = (dates.max() - dates.min()).days + 1
        return duration <= threshold_days
    except Exception as e:
        print(f"Error in extra_day_billing_check: {e}")
        return False

@timed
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
    history_df = history_df.copy()
    
    ts = parse_datetime(date, time)
    if not ts:
        return False
        
    history_df.loc[:, "Timestamp"] = pd.to_datetime(history_df["Date"].astype(str) + " " + history_df["Time"])
    
    overlaps = history_df[(history_df["Provider ID"] == provider_id)]
    for t in overlaps["Timestamp"]:
        if abs((t - ts).total_seconds()) <= threshold_minutes * 60:
            return True
    return False

@timed
def upcoding_check(diagnosis, service):
    """
    Detects if a service is upcoded — i.e., more expensive than appropriate for the diagnosis.

    Parameters:
        diagnosis (str): ICD diagnosis code (e.g., 'J18' for pneumonia).
        service (str): CPT code or service name (e.g., 'MRI', 'Chest CT').

    Returns:
        bool: True if service appears to be upcoded, False if appropriate.
    """
    
    # Get severity scores or default to 0.5
    diag_score = diagnosis_severity.get(diagnosis, 0.5)
    service_score = service_severity.get(service, 0.5)

    # Upcoding = service severity > diagnosis severity + 0.4
    return service_score > diag_score + 0.1

@timed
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

@timed
def unnecessary_test_check(diagnosis, service, patient_id, service_date, history_df_, window_days):
    """
    Checks whether the billed service is unnecessary for the given diagnosis,
    considering both policy compatibility and patient history.

    Parameters:
        diagnosis (str): ICD code for the diagnosis.
        service (str): The medical service/test billed.
        patient_id (str): Unique patient ID.
        service_date (datetime): Date of the current service.
        history_df (pd.DataFrame): Historical claims data.
        window_days (int): Look-back window in days for redundancy check.

    Returns:
        bool: True if the service is unnecessary or redundant, False if appropriate.
    """
    history_df =  history_df_.copy()  
    
    # History-based redundancy check
    history_df.loc[:, "Date"] = pd.to_datetime(history_df['Date'])
        
    try:
        lookback_start = pd.to_datetime(service_date) - pd.Timedelta(days=window_days)
    except:
        return False

    recent_same_test = history_df[
        (history_df['Patient ID'] == patient_id) &
        ### (history_df['Diagnosis'] == diagnosis) &
        (history_df['CPT_HCPCS'] == service) &
        (history_df['Date'] >= lookback_start) &
        (history_df['Date'] <  pd.to_datetime(service_date))
    ]

    if not recent_same_test.empty:
        return True  # Already done recently → redundant → unnecessary

    return False  # Allowed & no recent duplicate → appropriate

@timed
def multiple_unnecessary_services(patient_id, service,  service_date, history_df, incompatible_pairs):
        
    """
    Checks if multiple services in the same visit are unnecessary together.

    Args:
        services (list): Services billed together.
        ncompatible_pairs (list of lists): Known redundant pairs.

    Returns:
        bool: True if the bundle is suspicious.
    """
    
    # Filter patient claims on same day
    test_data = history_df[
        (history_df['Patient ID'] == patient_id) &
        (history_df['Date'] == service_date)
    ]
    
    # Loop through matching rows
    for k in range(len(test_data)):
        # Get existing service in the claim
        existing_service = test_data.iloc[k]['CPT_HCPCS']
        services = [existing_service, service]
    
        # Check incompatible pairs
        for pair in incompatible_pairs:
            if all(s in services for s in pair):
                return True  # Found redundant or incompatible pair
    
    return False  # No match found

@timed
def kickback_check(row, df):
    
    # Prepare and append the new row
    try:
        row_ = {
            'Patient ID': row['Patient ID'],
            'Provider ID': row['Provider ID'],
            'Date': pd.to_datetime(row['Date']),
            'Time': row.get('Time', None),
            'POS': row.get('POS', None),
            'Diagnosis': row['Diagnosis'],
            'CPT_HCPCS': row['CPT_HCPCS']
        }
    except:
        return False
    
    df = pd.concat([df, pd.DataFrame([row_])], ignore_index=True)

    # Convert Date to datetime
    df['Date'] = pd.to_datetime(df['Date'])

    # Count unique patients per provider
    provider_patient_counts = df.groupby(['Provider ID', 'Patient ID']).size().reset_index(name='Visit Count')

    # Flag providers who refer the same patient unusually often
    suspicious_referrals = provider_patient_counts[provider_patient_counts['Visit Count'] > 3]

    # High correlation with expensive services
    expensive_services = df[df['CPT_HCPCS'].isin(cpt_value_map['High'])]
    high_referrers = expensive_services['Provider ID'].value_counts()
    top_suspect_providers = high_referrers[high_referrers > 10].index.tolist() ### 25

    # Combine both flags
    df['kickback_fraud'] = df.apply(lambda row: int(
        (row['Provider ID'], row['Patient ID']) in 
        set(zip(suspicious_referrals['Provider ID'], suspicious_referrals['Patient ID'])) or 
        row['Provider ID'] in top_suspect_providers
    ), axis=1)

    kickback_fraud = df.iloc[-1]['kickback_fraud']
    
    return kickback_fraud

@timed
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

def is_phantom_billing_invalid(service_justification):
    """
    Returns True if the Service Justification matches the invalid pattern for Phantom Billing / Unperformed Services.
    """
    expected = PHANTOM_BILLING_UNPERFORMED_SERVICES['Service Justification']
    return service_justification == expected
@timed
def fraud_detection(rf, encoders, row):
    """
    Runs a trained ML model on a claim row to detect likely fraud.
    
    Args:
        rf: Trained classifier (e.g., RandomForestClassifier).
        encoders (dict): Dictionary of LabelEncoders per categorical feature.
        row (dict or Series): Cleaned claim input row.
    
    Returns:
        bool: True if model predicts fraud ("Invalid"), else False.
    
    Raises:
        ValueError: If unseen labels are found and 'Unknown' is not in encoder classes.
    """

    x_new = pd.DataFrame([row])

    # Example: Referral flag
    x_new['Referral'] = np.where(x_new['Referral'].isna(), 0, 1)

    for col in x_new.columns:
        if x_new[col].dtype == 'object' and col in encoders:
            x_new[col] = x_new[col].fillna('Unknown').astype(str)

            unseen = set(x_new[col].unique()) - set(encoders[col].classes_)
            if unseen:
                if 'Unknown' in encoders[col].classes_:
                    x_new[col] = x_new[col].apply(
                        lambda x: x if x in encoders[col].classes_ else 'Unknown'
                    )
                else:
                    raise ValueError(
                        f"Unseen labels {unseen} in '{col}' and no fallback!"
                    )

            x_new[col] = encoders[col].transform(x_new[col])

    # Predict using expected columns
    X_input = x_new[rf.feature_names_in_]
    return rf.predict(X_input)[0]=='Invalid'

    """
    Run a trained model on a single claim row to decide if it's likely fraud.

    Compatible with models saved by training_pipeline.py:
      - SMOTENC path: a plain RandomForest expecting ordinal-encoded categoricals.
      - SMOTE+OneHot path: an sklearn/imblearn Pipeline that still expects
        ordinal ints for categorical columns (then one-hots internally).

    Args:
        rf: Trained classifier or sklearn/imblearn Pipeline.
        encoders: dict[str, LabelEncoder] produced by training_pipeline.py.
        row: dict or pandas.Series for a single claim.

    Returns:
        bool: True if model predicts "Invalid", else False.
    """
    # 1) Normalize to 1-row DataFrame
    x_new = pd.DataFrame([dict(row)])

    # 2) Referral presence → 0/1 (mirrors training)
    if "Referral" in x_new.columns:
        x_new["Referral"] = np.where(
            x_new["Referral"].isna() | x_new["Referral"].astype(str).isin(["", "N/A"]),
            0, 1
        ).astype(int)

    # 3) Ensure POS is numeric (bytes/str -> int; NaN -> 0)
    if "POS" in x_new.columns:
        v = x_new.iloc[0]["POS"]
        if isinstance(v, (bytes, bytearray, memoryview)):
            x_new.loc[:, "POS"] = int.from_bytes(bytes(v), byteorder="little", signed=False)
        else:
            x_new["POS"] = pd.to_numeric(x_new["POS"], errors="coerce").fillna(0).astype(int)

    # 4) Apply saved LabelEncoders (ordinal coding for categoricals)
    enc_map = encoders if isinstance(encoders, dict) else {}
    for col, le in enc_map.items():
        # Ensure column exists; if missing, create as "Unknown"
        if col not in x_new.columns:
            x_new[col] = "Unknown"
        ser = x_new[col].astype(str).fillna("Unknown")
        known = getattr(le, "classes_", np.array(["Unknown"]))
        # Map unseen to "Unknown" when available, else to first known class
        if "Unknown" in known:
            ser = ser.where(ser.isin(known), "Unknown")
        else:
            ser = ser.where(ser.isin(known), known[0])
        x_new[col] = le.transform(ser)

    # 5) If estimator exposes its expected features, align and fill missing with 0
    if hasattr(rf, "feature_names_in_"):
        for col in rf.feature_names_in_:
            if col not in x_new.columns:
                x_new[col] = 0
        X_input = x_new[rf.feature_names_in_]
    else:
        # Pipelines often select columns internally; just pass what we have
        X_input = x_new

    # 6) Predict and return boolean
    pred = rf.predict(X_input)
    return str(pred[0]).lower() == "invalid"


def sort_rules_by_priority(rules):
    return sorted(rules, key=lambda r: r.get("priority", 10))
    
# ==========================
# Rule evaluation engine
# ==========================
def evaluate_rules(current_row, history_df, rules, provider_role="doctor", evidence_logs=None,
                     homebound_registry=None):
    """
    Main rule evaluation engine for tiered fraud rules.
    
    Applies both tier 1 (model + static rules) and tier 2 (pattern and frequency-based) rules
    to a single claim row using the historical context.
    
    Args:
        current_row (dict): Current claim row.
        history_df (pd.DataFrame): Historical claims for context.
        rules (dict): Dictionary of tiered rules.
        provider_role (str): Role of the provider.
        evidence_logs (DataFrame, optional): Supporting documents or logs.
        homebound_registry (DataFrame, optional): Registry for contextual checks.
    
    Returns:
        tuple:
            - total_score (float)
            - alerts (list of str)
            - metadata (dict): Includes component scores and fraud types.
    """

    
    alerts = []
    total_score = 0
    
    t1_alerts = []
    t1_score = 0
    
    kickback_score = 0
    unnecessary_lab_score = 0
    upcoding_score = 0
    multiple_unnecessary_service_score = 0

    kickback_alert = 0
    unnecessary_lab_alert = 0
    upcoding_alert = 0
    multiple_unnecessary_service_alert = 0    
    T1_flagged = 0 
    T2_flagged = 0
    frauds = []
 
    history_df = preprocess_history_df(history_df)
        
    def format_alert(indicator, details):
        return {
            "indicator": indicator,
            "details": details,

        }

    # Sort by priority
    sorted_t1 = sort_rules_by_priority(rules['tier1'])
    sorted_t2 = sort_rules_by_priority(rules['tier2'])

    for rule in sorted_t1:
        alert_triggered = False
        alert_details = ""
        indicator = rule['indicator']
        score = float(re.search(r'\(\+([\d.]+)\)', indicator).group(1))

        if rule['type'] == 'revoked_check':
            field = current_row.get("Patient ID") if 'patient' in rule['field'] else current_row.get("Provider ID")
            if lookup(field, rule['dataset']):
                alert_triggered = True
                alert_details = f"{indicator}: {field} found in {rule['dataset']}"

        elif rule['type'] == 'deceased_check':
            field = current_row.get("Patient ID") if 'patient' in rule['field'] else current_row.get("Provider ID")
            if lookup(field, rule['dataset']):
                alert_triggered = True
                alert_details = f"{indicator}: {field} is deceased in {rule['dataset']}"
                
        elif rule['type'] == 'absent_check':
            field_name = rule['field']
            field_value = current_row.get("Patient ID") if 'patient' in field_name else current_row.get("Provider ID")
            if lookup(field_value, rule['dataset']):
                alert_triggered = True
                alert_details = f"{indicator}: {field_value} was marked absent in {rule['dataset']}"

        elif rule['type'] == 'revoked_provider_check':
            field_value = current_row.get("Provider ID")
            if lookup(field_value, rule['dataset']):
                alert_triggered = True
                alert_details = f"{indicator}: Provider {field_value} was found in revoked list ({rule['dataset']})."


        elif rule['type'] == 'absent_provider_check':
            field_value = current_row.get("Provider ID")
            if lookup(field_value, rule['dataset']):
                alert_triggered = True
                alert_details = f"{indicator}: Provider {field_value} was absent during reported service time per {rule['dataset']}"
        #5        

        elif rule['type'] == 'provider_service_check':
            if provider_service_check(current_row['CPT_HCPCS'], provider_roles.get(current_row['Provider ID'], ""), allowed_roles):
                alert_triggered = True
                alert_details = f"{indicator}: {current_row['Provider ID']} not authorized for {current_row['CPT_HCPCS']}"

        #elif rule['type'] == 'co_presence_check':
        #    if presence_logs is not None and co_presence_check(current_row["Patient ID"], current_row["Provider ID"],
        #                                                       current_row["Date"], current_row["Time"],
        #                                                       presence_logs):
        #        alert_triggered = True
        #        alert_details = f"{indicator}: No co-presence found within time window"

        #elif rule['type'] == 'service_evidence_check':
        #    if evidence_logs is not None and service_evidence_check(current_row["Patient ID"], current_row["Provider ID"],
        #                                                            current_row["CPT_HCPCS"], current_row["Date"],
        #                                                            evidence_logs):
        #        alert_triggered = True
        #        alert_details = f"{indicator}: No documentation found for service"
        
        ## =========== new added ============
        # ============================
        # new add FRAUD TYPES
        # ============================
        
        elif rule['type'] == 'upcoding_overbilling_check':
            model = MODELS["upcoding"]["model"]
            label_encode = MODELS["upcoding"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Upcoding/overbilling pattern detected"
                frauds.append("Upcoding / Overbilling")
        
        elif rule['type'] == 'lab_testing_fraud_check':
            model = MODELS["lab_testing"]["model"]
            label_encode = MODELS["lab_testing"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Invalid lab testing pattern detected"
                frauds.append("Lab Testing Fraud")
        
        elif rule['type'] == 'dme_fraud_check':
            model = MODELS["dme"]["model"]
            label_encode = MODELS["dme"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Invalid DME claim detected"
                frauds.append("DME Fraud")
        
        elif rule['type'] == 'hospice_home_health_check':
            model = MODELS["hospice_home"]["model"]
            label_encode = MODELS["hospice_home"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Invalid Hospice/Home Health pattern detected"
                frauds.append("Hospice/Home Health Fraud")
        
        elif rule['type'] == 'false_claims_act_check':
            model = MODELS["false_claims"]["model"]
            label_encode = MODELS["false_claims"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: False Claims Act pattern detected"
                frauds.append("False Claims Act Violation")
        
        elif rule['type'] == 'grant_research_fraud_check':
            model = MODELS["grant_research"]["model"]
            label_encode = MODELS["grant_research"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Invalid Grant/Research pattern detected"
                frauds.append("Grant / Research Fraud")
        
        elif rule['type'] == 'kickback_referral_check':
            model = MODELS["kickbacks"]["model"]
            label_encode = MODELS["kickbacks"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Kickback or referral fraud pattern detected"
                frauds.append("Kickbacks and Referral Fraud")
        
        elif rule['type'] == 'money_laundering_check':
            model = MODELS["money_laundering"]["model"]
            label_encode = MODELS["money_laundering"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Money laundering/wire fraud pattern detected"
                frauds.append("Money Laundering / Wire Fraud")
        
        elif rule['type'] == 'rpm_telehealth_check':
            model = MODELS["rpm_telemedicine"]["model"]
            label_encode = MODELS["rpm_telemedicine"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: RPM/Telehealth pattern detected"
                frauds.append("RPM/Telemedicine Fraud")
        
        elif rule['type'] == 'dataset_system_fraud_check':
            model = MODELS["software_claims"]["model"]
            label_encode = MODELS["software_claims"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Invalid software/claims system pattern detected"
                frauds.append("Software/Claims System Fraud")
        
        elif rule['type'] == 'phantom_billing_check': ### 
            if is_phantom_billing_invalid(current_row.get("Service_Justification")):
                alert_triggered = True
                alert_details = f"{indicator}: Phantom billing pattern detected"
                frauds.append("Phantom Billing / Unperformed Services")
        
        elif rule['type'] == 'prescription_fraud_check':
            model = MODELS["prescription"]["model"]
            label_encode = MODELS["prescription"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
                        
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Prescription fraud pattern detected"   
                frauds.append("Prescription Fraud")
                
        elif rule['type'] == 'identity_patient_fraud_check':
            model = MODELS["identity"]["model"]
            label_encode = MODELS["identity"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Patient ID found in known invalid/stolen list" 
                frauds.append("Identity/Patient Fraud")
                
        elif rule['type'] == 'covid_19_fraud_check':
            model = MODELS["covid"]["model"]
            label_encode = MODELS["covid"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Patient ID found in known invalid/stolen list" 
                frauds.append("COVID-19 Fraud")
                
        elif rule['type'] == 'other_fraud_check':
            model = MODELS["other"]["model"]
            label_encode = MODELS["other"]["label_encoder"]
            row_clean = current_row.drop(['Patient ID', 'Provider ID', 'Date', 'Time'])
            
            if fraud_detection(model, label_encode, row_clean):
                alert_triggered = True
                alert_details = f"{indicator}: Patient ID found in known invalid/stolen list" 
                frauds.append("Other")
                
        if alert_triggered:
            T1_flagged = 1
            total_score += score
            alerts.append(alert_details)     
            t1_score += score
            t1_alerts.append(alert_details)               
            
        ## ==================================
    
    for rule in sorted_t2:  
                
        alert_triggered = False
        alert_details = ""
        indicator = rule['indicator']
        score = float(re.search(r'\(\+([\d.]+)\)', indicator).group(1))

        if rule['type'] == 'location_time_check':
            if location_time_check(history_df, current_row, rule['threshold_minutes']):
                alert_triggered = True
                alert_details = f"{indicator}: Service occurred at multiple locations within {rule['threshold_minutes']} minutes"

        elif rule['type'] == 'daily_volume_check':
            if daily_volume_check(history_df, current_row, rule['threshold'], rule['time_window_minutes']):
                alert_triggered = True
                alert_details = f"{indicator}: More than {rule['threshold']} services within {rule['time_window_minutes']} minutes"

        elif rule['type'] == 'order_diagnosis_check':
            if not check_order_matches_diagnosis(current_row.get("CPT_HCPCS", ""), current_row.get("Diagnosis", ""), diagnosis_service_map):
                alert_triggered = True
                alert_details = f"{indicator}: Service '{current_row.get('CPT_HCPCS', '')}' not matched with diagnosis '{current_row.get('Diagnosis', '')}'"
        # 10
        elif rule['type'] == 'duplicate_service_check':
            if duplicate_service_check(history_df, current_row, rule['time_window_days']):
                alert_triggered = True
                alert_details = f"{indicator}: Duplicate services within {rule['time_window_days']} days"

        elif rule['type'] == 'extra_day_billing_check':
            service = current_row["CPT_HCPCS"]
            patient = current_row["Patient ID"]
            threshold_days = rule["threshold_days"]
            
            if extra_day_billing_check(service, patient, history_df, threshold_days =threshold_days):
                alert_triggered = True
                               
                alert_details = f"{indicator}: {service} for {patient} was detected within {threshold_days} days"

        elif rule['type'] == 'overlap_service_check':
            threshold_minutes = rule['threshold_minutes']
            if overlap_service_check(current_row["Provider ID"], current_row["Date"], current_row["Time"], history_df, threshold_minutes=threshold_minutes):
                alert_triggered = True
                alert_details = f"{indicator}: Overlapping services detected in {threshold_minutes}"

        elif rule['type'] == 'upcoding_check':
            if upcoding_check(current_row["Diagnosis"], current_row["CPT_HCPCS"]):
                alert_triggered = True
                upcoding_alert = f"{indicator}: Potential upcoding — {current_row['CPT_HCPCS']} may exceed diagnosis severity"
                upcoding_score = score
        #elif rule['type'] == 'contractor_upcoding_check':
        #    if contractor_upcoding_check(current_row["Provider ID"], current_row["CPT_HCPCS"], contractor_scope_map):
        #        alert_triggered = True
        #        alert_details = f"{indicator}: Contractor not authorized for {current_row['CPT_HCPCS']}"
        # 15            
        elif rule['type'] == 'unnecessary_test_check':
            
            diagnosis = current_row["Diagnosis"]
            service = current_row["CPT_HCPCS"]
            patient_id = current_row["Patient ID"]
            service_date = current_row.get("Date", None)
            window_days = clinical_intervals.get(service, 30)
            if unnecessary_test_check(diagnosis, service, patient_id, service_date, history_df, window_days):            
                alert_triggered = True
                unnecessary_lab_alert = f"{indicator}: same {current_row['CPT_HCPCS']} done within {window_days} days"
                unnecessary_lab_score = score
                
        elif rule['type'] == 'multiple_unnecessary_services':
            if multiple_unnecessary_services(current_row["Patient ID"], current_row["CPT_HCPCS"], current_row["Date"], history_df, mutually_exclusive_services):
                                            
                alert_triggered = True
                multiple_unnecessary_service_alert = f"{indicator}: Multiple similar services detected recently"
                
                multiple_unnecessary_service_score = score

        elif rule['type'] == 'kickback_check':
            if kickback_check(current_row, history_df):
                alert_triggered = True
                kickback_alert = f"{indicator}: Suspicious referral pattern"
                kickback_score = score

        elif rule['type'] == 'sector_specific_check1':
            if current_row.get("Order_service"):
                if sector_specific_check(current_row["CPT_HCPCS"],
                                         current_row["Vendor's service"],
                                         rule['params']["sector"]):
                    alert_triggered = True
                    alert_details = f"{indicator}: Escalation from {current_row['CPT_HCPCS']} to {current_row['Vendor\'s service']} suspicious"
        
        if alert_triggered:
            T2_flagged = 1
            if ((rule['type'] != 'kickback_check') and (rule['type'] != 'multiple_unnecessary_services') and \
                (rule['type'] != 'unnecessary_test_check') and (rule['type'] != 'upcoding_check')):
                total_score += score
                alerts.append(alert_details)

    return total_score, alerts, {
            "kickback": kickback_score, 
            "kickback_alert": kickback_alert,
            "unnecessary_lab": unnecessary_lab_score, 
            "unnecessary_lab_alert": unnecessary_lab_alert,
            "upcoding": upcoding_score, 
            "upcoding_alert": upcoding_alert,
            "multiple_unnecessary_services": multiple_unnecessary_service_score,
            "multiple_unnecessary_services_alert": multiple_unnecessary_service_alert,
            "T1_flagged":T1_flagged,
            "T2_flagged":T2_flagged,
            "frauds": frauds,
            "t1_score": t1_score,
            "t1_alerts": t1_alerts,
        }


@timed
def evaluate_waste_abuse(current_row, history_df, rules):
    """
    Optimized version of waste/abuse rule evaluation.
    
    Improves performance by pre-filtering patient and provider data.
    Returns rule hits and scores for reporting.
    
    Args:
        current_row (dict): The current claim under evaluation.
        history_df (pd.DataFrame): Historical claims dataset.
        rules (dict): Rule definitions (YAML-derived).
    
    Returns:
        tuple:
            - waste_score (float)
            - abuse_score (float)
            - waste_alerts (list of str)
            - abuse_alerts (list of str)
            - timings (dict): Timing per rule condition.
    """

    waste_score = 0
    abuse_score = 0
    waste_alerts = []
    abuse_alerts = []
    timings = {}

    # Ensure Timestamp for fast reuse
    history_df = preprocess_history_df(history_df)
    current_date = pd.to_datetime(current_row["Date"], errors="coerce")
    if current_date is pd.NaT:
        return waste_score, abuse_score, waste_alerts, abuse_alerts, timings

    # Pre-filter patient & provider slice once
    pid = current_row["Patient ID"]
    provider_id = current_row["Provider ID"]
    patient_df = history_df[history_df["Patient ID"] == pid]
    provider_df = history_df[history_df["Provider ID"] == provider_id]

    # ================================
    # WASTE RULES
    # ================================
    for rule in rules.get("waste", []):
        start = time.perf_counter()

        condition = rule["condition"]
        score = rule.get("score", 0)
        indicator = rule["indicator"]
        params = rule.get("params", {})

        triggered = False

        if condition == "duplicate_test":
            lookback = current_date - pd.Timedelta(days=params["window_days"])
            recent = patient_df[
                (patient_df["CPT_HCPCS"].isin(params["service_list"])) &
                (patient_df["Timestamp"] >= lookback) &
                (patient_df["Timestamp"] < current_date)
            ]
            if not recent.empty:
                waste_alerts.append(f"{indicator}: {len(recent)} duplicates in {params['window_days']}d")
                waste_score += score
                triggered = True

        elif condition == "exceeds_pt_sessions":
            window_start = current_date - pd.Timedelta(days=30)
            pt_sessions = patient_df[
                (patient_df["CPT_HCPCS"] == "Physical Therapy") &
                (patient_df["Timestamp"] >= window_start) &
                (patient_df["Timestamp"] <= current_date)
            ]
            if len(pt_sessions) > params["threshold"]:
                waste_alerts.append(f"{indicator}: PT sessions exceeded ({len(pt_sessions)} > {params['threshold']})")
                waste_score += score
                triggered = True

        elif condition in ["redundant_screening", "excessive_lab_panels", "frequent_xray"]:
            service = current_row.get("CPT_HCPCS")
            lookback = current_date - pd.Timedelta(days=params["window_days"])
            recent = patient_df[
                (patient_df["CPT_HCPCS"] == service) &
                (patient_df["Timestamp"] >= lookback) &
                (patient_df["Timestamp"] < current_date)
            ]
            if not recent.empty:
                waste_alerts.append(f"{indicator}: {len(recent)} redundant {service}s in {params['window_days']}d")
                waste_score += score
                triggered = True

        timings[f"waste_{condition}"] = time.perf_counter() - start

    # ================================
    # ABUSE RULES
    # ================================
    for rule in rules.get("abuse", []):
        start = time.perf_counter()

        condition = rule["condition"]
        score = rule.get("score", 0)
        indicator = rule["indicator"]
        params = rule.get("params", {})

        triggered = False

        if condition == "upcoding_modifier":
            if "modifiers" in current_row:
                used_mods = set(current_row["modifiers"])
                flagged = [m for m in params["modifiers"] if m in used_mods]
                if flagged:
                    abuse_alerts.append(f"{indicator}: Upcoding mods used: {', '.join(flagged)}")
                    abuse_score += score
                    triggered = True

        elif condition == "modifier_volume_abuse":
            if "modifiers" in history_df.columns:
                today_mods = provider_df[
                    provider_df["Date"] == current_row["Date"]
                ]
                mod_count = today_mods["modifiers"].dropna().apply(
                    lambda mods: len(mods) if isinstance(mods, list) else 0
                ).sum()
                if mod_count > params["modifier_threshold"]:
                    abuse_alerts.append(f"{indicator}: Mod volume high: {mod_count} > {params['modifier_threshold']}")
                    abuse_score += score
                    triggered = True

        elif condition == "excessive_referrals":
            lookback = current_date - pd.Timedelta(days=params["window_days"])
            referrals = provider_df[
                (provider_df["Timestamp"] >= lookback) &
                (provider_df["Timestamp"] < current_date)
            ]
            if len(referrals) > params["referral_threshold"]:
                abuse_alerts.append(f"{indicator}: {len(referrals)} referrals > {params['referral_threshold']} in {params['window_days']}d")
                abuse_score += score
                triggered = True


    return waste_score, abuse_score, waste_alerts, abuse_alerts




