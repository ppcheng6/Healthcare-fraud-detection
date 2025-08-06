# ===================================
# ai_model.py
# ===================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
from joblib import Parallel, delayed
from backend.data_set import (
    diagnosis_service_map, screening_cpts, clinical_intervals,
    cpt_icd_frequency, provider_roles, allowed_roles,
    mutually_exclusive_services, diagnosis_severity, service_severity
)
import time


# ===================================
# Batch Isolation Forest Trainer
# ===================================

class IsolationForestBatchTrainer:
    """
    A batch-based trainer for Isolation Forest models used in anomaly detection over streaming or incremental datasets.
    
    This class supports conditional training and scoring of Isolation Forest models based on the number of
    new rows added to the dataset. It is designed to avoid retraining too frequently, improving performance
    when used in production or real-time environments.
    
    Attributes:
        contamination (float): The proportion of outliers in the data used to fit the model (default 0.1).
        min_rows (int): Minimum number of rows required before training can begin (default 10).
        batch_size (int): Number of new rows required to trigger retraining (default 100).
        last_trained_at (int): Tracks the number of rows seen at the last training time.
        scaler (MinMaxScaler): Scaler used to normalize feature values before training/scoring.
        model (IsolationForest): The underlying anomaly detection model.
        is_trained (bool): Flag indicating whether the model has been trained at least once.
    
    Methods:
        maybe_train(features_df):
            Trains or updates the model if new data exceeds the batch threshold.
            Returns a normalized anomaly score for the latest observation.
    """
    def __init__(self, contamination=0.1, min_rows=10, batch_size=100):
        self.contamination = contamination
        self.min_rows = min_rows
        self.batch_size = batch_size
        self.last_trained_at = 0
        self.scaler = MinMaxScaler()
        self.model = IsolationForest(contamination=self.contamination, random_state=42)
        self.is_trained = False

    def maybe_train(self, features_df):
        """
    Trains the Isolation Forest model if enough new data has arrived (based on `batch_size`),
    or scores using the existing model if it's already trained.
    
    Args:
        features_df (pd.DataFrame): DataFrame of input features for anomaly detection.
    
    Returns:
        float: A normalized anomaly score for the most recent row in the input features.
               If the number of rows is insufficient, returns 0.0.
    """
        n_rows = len(features_df)
        if n_rows < self.min_rows:
            return 0.0  # Not enough rows to train

        # Retrain if enough new data has arrived
        if not self.is_trained or (n_rows - self.last_trained_at) >= self.batch_size:
            scaled = self.scaler.fit_transform(features_df)
            self.model.fit(scaled)
            self.last_trained_at = n_rows
            self.is_trained = True
        else:
            scaled = self.scaler.transform(features_df)

        scores = -self.model.decision_function(scaled)
        return normalize(scores[-1], scores.min(), scores.max())

# ===================================
# Global IsolationForestBatchTrainers
# ===================================

kickback_trainer = IsolationForestBatchTrainer()
unnecessary_services_trainer = IsolationForestBatchTrainer()
unnecessary_labs_trainer = IsolationForestBatchTrainer()
upcoding_trainer = IsolationForestBatchTrainer()
waste_trainer = IsolationForestBatchTrainer()
abuse_trainer = IsolationForestBatchTrainer()

# ===================================
# General utilities
# ===================================

def normalize(score, min_val, max_val):
    """ Safely normalize a score """
    if max_val - min_val < 1e-6:
        return 0.0
    return (score - min_val) / (max_val - min_val)

def safe_train_isolation_forest(features_df, min_rows=10, contamination=0.1):
    if len(features_df) < min_rows:
        return 0.0
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(features_df)
    clf = IsolationForest(contamination=contamination, random_state=42)
    clf.fit(scaled)
    scores = -clf.decision_function(scaled)
    return normalize(scores[-1], scores.min(), scores.max())

def timed(func):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[TIMER] {func.__name__} took {elapsed:.6f} seconds")
        return result
    return wrapper
# ===================================
# Kickback Scheme Detection (vectorized)
# ===================================
@timed
def kickback_scheme(df):
    """
    Detects potential kickback schemes based on vendor concentration and patient-provider patterns.
    
    Args:
        df (pd.DataFrame): Input claims data including columns ['Provider ID', 'Vendor', 'Patient ID', 'kickback'].
    
    Returns:
        tuple: (score (float), updated DataFrame)
    """

    scaler = MinMaxScaler()
    
    if 'Vendor' in df.columns:
        group_counts = df.groupby(['Provider ID', 'Vendor'])['Patient ID'].nunique().reset_index(name='unique_patient_count')
        df = df.merge(group_counts, on=['Provider ID', 'Vendor'], how='left')
        scaled = scaler.fit_transform(group_counts[['unique_patient_count']])
        kickback_pattern = scaled[-1] if len(scaled) else 0.0
        vendor_network = df.groupby('Provider ID')['Vendor'].nunique().reset_index(name='unique_vendors')
        vendor_total = df['Vendor'].nunique() - 1
        df = df.merge(vendor_network, on='Provider ID', how='left')
        network_score = df['unique_vendors'] / vendor_total if vendor_total > 0 else 0.0
    else:
        group_counts = df.groupby(['Provider ID', 'Patient ID']).size().reset_index(name='visit_count1')
        df = df.merge(group_counts, on=['Provider ID', 'Patient ID'], how='left')
        scaled = scaler.fit_transform(group_counts[['visit_count1']])
        kickback_pattern = scaled[-1] if len(scaled) else 0.0
        network_score = 0.0

    fraud_signal = kickback_pattern + network_score
    historical = df['kickback'][:-1].tolist() + [fraud_signal[0]]
    score = normalize(fraud_signal, min(historical), max(historical))
    df.at[df.index[-1], 'kickback'] = fraud_signal
    return score, df

# ===================================
# Multiple Unnecessary Services (vectorized)
# ===================================
@timed
def multiple_unnecessary_services(df):
    """
    Scores a patient-provider encounter for redundant or excessive service usage.
    
    Args:
        df (pd.DataFrame): Input data with columns ['Patient ID', 'Provider ID', 'Date', 'CPT_HCPCS', 'Diagnosis'].
    
    Returns:
        tuple: (score (float), updated DataFrame)
    """

    last_row = df.iloc[-1]
    key = (last_row['Patient ID'], last_row['Provider ID'], last_row['Date'])
    group = df[
        (df['Patient ID'] == key[0]) &
        (df['Provider ID'] == key[1]) &
        (df['Date'] == key[2])
    ]
    services = group['CPT_HCPCS'].tolist()
    dx = group['Diagnosis'].iloc[0]
    num_services = len(services)
    redundant = sum(1 for pair in mutually_exclusive_services if all(s in services for s in pair))
    avg_compatibility = np.mean([1.0 if s in diagnosis_service_map.get(dx, []) else 0.0 for s in services])
    duplicate = int(len(services) != len(set(services)))
    df.loc[df.index[-1], ['num_services', 'redundant', 'avg_compatibility', 'duplicate']] = [num_services, redundant, avg_compatibility, duplicate]
    features = df[['num_services', 'redundant', 'avg_compatibility', 'duplicate']]
    score = unnecessary_services_trainer.maybe_train(features)
    return score, df


# ===================================
# Unnecessary Lab Tests (vectorized)
# ===================================
@timed
def unnecessary_lab_tests_completed(df):
    """
    Analyzes if a lab test was unnecessary based on frequency and provider behavior.
    
    Args:
        df (pd.DataFrame): Claims data including test timestamps and provider IDs.
    
    Returns:
        tuple: (score (float), updated DataFrame)
    """
    
    
    df['Date'] = pd.to_datetime(df['Date'])
    last_row = df.iloc[-1]
    pid, cpt, svc_date = last_row['Patient ID'], last_row['CPT_HCPCS'], last_row['Date']
    past = df[(df['Patient ID'] == pid) & (df['CPT_HCPCS'] == cpt) & (df['Date'] < svc_date)]
    freq_30d = past[past['Date'] >= svc_date - pd.Timedelta(days=30)].shape[0]
    recent_days = (svc_date - past['Date'].max()).days if not past.empty else np.nan
    redundant_flag = int(recent_days < 7) if not np.isnan(recent_days) else 0
    provider_counts = df['Provider ID'].value_counts()
    provider_rank = provider_counts.rank(ascending=False).get(last_row['Provider ID'], np.nan)
    overused_provider = int(provider_rank < 10) if not np.isnan(provider_rank) else 0
        
    df.loc[df.index[-1], ['freq_30d', 'redundant_flag', 'overused_provider']] = [freq_30d, redundant_flag, overused_provider]
    features = df[['freq_30d', 'redundant_flag', 'overused_provider']]
    score = unnecessary_labs_trainer.maybe_train(features)
    return score, df

# ===================================
# Upcoding Detection (vectorized)
# ===================================
@timed
def up_coding_service(df):
    """
    Detects upcoding by comparing diagnosis severity vs. procedure complexity and scope of practice.
    
    Args:
        df (pd.DataFrame): Claim row with ['Provider ID', 'CPT_HCPCS', 'Diagnosis', 'patient_age'].
    
    Returns:
        tuple: (score (float), updated DataFrame)
    """

    last_row = df.iloc[-1]
    provider_id = last_row['Provider ID']
    cpt = last_row['CPT_HCPCS']
    icd = last_row['Diagnosis']
    role = provider_roles.get(provider_id, '')
    scope_allowed = allowed_roles.get(cpt, [])
    scope_flag = 1.0 if role in scope_allowed else 0.0
    dx_severity = diagnosis_severity.get(icd, 0.5)
    svc_complexity = service_severity.get(cpt, 0.5)
    severity_ratio = abs(svc_complexity - dx_severity)
    scope_violation = int(scope_flag < 0.3)
    age_flag = int((last_row.get('patient_age', 45) < 18) and icd == 'ICD3')
    df.loc[df.index[-1], ['severity_ratio', 'scope_violation', 'age_flag']] = [severity_ratio, scope_violation, age_flag]
    features = df[['severity_ratio', 'scope_violation', 'age_flag']]
    score = upcoding_trainer.maybe_train(features)
    return score, df    

# ===================================
# Waste Detection (vectorized)
# ===================================
@timed
def waste_detection(df):
    """
    Flags waste based on early repeat services, screening frequency, and overuse.
    
    Args:
        df (pd.DataFrame): Claims data including Date, CPT_HCPCS, and clinical guidelines.
    
    Returns:
        tuple: (score (float), updated DataFrame)
    """

    df['Date'] = pd.to_datetime(df['Date'])
    last_row = df.iloc[-1]
    pid, cpt, icd, svc_date = last_row['Patient ID'], last_row['CPT_HCPCS'], last_row['Diagnosis'], last_row['Date']

    prev_date = df[
        (df['Patient ID'] == pid) &
        (df['CPT_HCPCS'] == cpt) &
        (df['Date'] < svc_date)
    ]['Date'].max()

    days_since = (svc_date - prev_date).days if pd.notna(prev_date) else np.nan
    repeat_violation = int(cpt in clinical_intervals and pd.notna(days_since) and days_since < clinical_intervals[cpt])
    pt_visits = df[(df['Patient ID'] == pid) & (df['CPT_HCPCS'] == cpt) & (df['Diagnosis'] == icd)].shape[0]
    freq_violation = int((cpt, icd) in cpt_icd_frequency and pt_visits > cpt_icd_frequency[(cpt, icd)])
    screen_count = df[(df['Patient ID'] == pid) & (df['CPT_HCPCS'] == cpt)].shape[0] if cpt in screening_cpts else 0
    over_screening = int(screen_count > 1)
    provider_daily = df[(df['Provider ID'] == last_row['Provider ID']) & (df['Date'] == svc_date)].shape[0]
    all_daily = df[['provider_util']][:-1]['provider_util'].tolist() + [provider_daily]
    provider_util_scaled = MinMaxScaler().fit_transform(np.array(all_daily).reshape(-1, 1)).flatten()[-1]
    df.loc[df.index[-1], ['repeat_violation', 'freq_violation', 'over_screening', 'provider_util']] = [repeat_violation, freq_violation, over_screening, provider_util_scaled]
    features = df[['repeat_violation', 'freq_violation', 'over_screening', 'provider_util']]
    score = waste_trainer.maybe_train(features)
    return score, df        

# ===================================
# Abuse Detection (vectorized)
# ===================================
@timed
def abuse_detection(df):
    """
    Scores potential abusive billing based on high-cost CPTs, rapid reuse, and provider volume.
    
    Args:
        df (pd.DataFrame): Claims data including visit counts, CPT codes, and provider history.
    
    Returns:
        tuple: (score (float), updated DataFrame)
    """

    df['Date'] = pd.to_datetime(df['Date'])
    last_row = df.iloc[-1]
    pid, provider_id, cpt, svc_date = last_row['Patient ID'], last_row['Provider ID'], last_row['CPT_HCPCS'], last_row['Date']
    visit_count = df[df['Patient ID'] == pid].shape[0]
    high_cost_flag = int(cpt in ['High'])
    past_same_service = df[(df['Patient ID'] == pid) & (df['CPT_HCPCS'] == cpt) & (df['Date'] < svc_date)]
    days_since = (svc_date - past_same_service['Date'].max()).days if not past_same_service.empty else np.nan
    repeat_same_service = int(pd.notna(days_since) and days_since < 30)
    daily_volume = df[(df['Provider ID'] == provider_id) & (df['Date'] == svc_date)].shape[0]
    all_daily = df[['provider_util']][:-1]['provider_util'].tolist() + [daily_volume]
    provider_util_scaled = MinMaxScaler().fit_transform(np.array(all_daily).reshape(-1, 1)).flatten()[-1]
    df.loc[df.index[-1], ['visit_count', 'repeat_same_service', 'provider_util', 'high_cost_flag']] = [visit_count, repeat_same_service, provider_util_scaled, high_cost_flag]
    features = df[['visit_count', 'repeat_same_service', 'provider_util', 'high_cost_flag']]
    score = abuse_trainer.maybe_train(features)
    return score, df      

# ===================================
# Batch run (parallel)
# ===================================
@timed
def run_all(df):
    """
    Sequentially runs all detection algorithms on the given DataFrame.
    
    Args:
        df (pd.DataFrame): Input data.
    
    Returns:
        tuple: (dict of scores, updated DataFrame)
    """

    results = {}
    for name, func in [
        ("kickback", kickback_scheme),
        ("multiple_unnecessary_services", multiple_unnecessary_services),
        ("unnecessary_lab_tests", unnecessary_lab_tests_completed),
        ("upcoding", up_coding_service),
        ("waste", waste_detection),
        ("abuse", abuse_detection)
    ]:
        score, df = func(df)  # Get updated df each time
        results[name] = score
    return results, df

def run_all_parallel(df):
    """
    Parallel version of `run_all`. Ensures thread-safe updates by deep-copying data.
    
    Args:
        df (pd.DataFrame): Input data.
    
    Returns:
        tuple: (dict of scores, updated DataFrame)
    """

    df = df.copy()
    tasks = [
        ("kickback", kickback_scheme),
        ("multiple_unnecessary_services", multiple_unnecessary_services),
        ("unnecessary_lab_tests", unnecessary_lab_tests_completed),
        ("upcoding", up_coding_service),
        ("waste", waste_detection),
        ("abuse", abuse_detection)
    ]

    # Each task runs on a deep copy so they don’t conflict
    results = Parallel(n_jobs=-1)(
        delayed(lambda name_func: (name_func[0],) + name_func[1](df.copy()))(name_func)
        for name_func in tasks
    )

    scores = {name: score for name, score, _ in results}

    # If you want to merge the updated DataFrames, choose how to do so:
    # Here we just take the first one arbitrarily
    updated_df = results[0][2] if results else df

    return scores, updated_df

def batch_run_fast(df):
    """
    Prepares data and runs all fraud detection models in parallel.
    
    Args:
        df (pd.DataFrame): Claims DataFrame.
    
    Returns:
        tuple: (dict of scores, updated DataFrame)
    """

    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    scores, updated_df = run_all_parallel(df)
    return scores, updated_df
