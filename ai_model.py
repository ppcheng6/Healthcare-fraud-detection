# ai_model.py 

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
import networkx as nx

from data_set import (
    diagnosis_service_map, screening_cpts, clinical_intervals,
    cpt_icd_frequency, compatible_map, provider_roles, allowed_roles,
    incompatible_pairs, diagnosis_severity, service_severity
)

# Enable explicit type safety
pd.set_option('future.no_silent_downcasting', True)

# ================================
# Utilities
# ================================

def normalize(score, min_val, max_val):
    """ Normalize score safely between 0 and 1 """
    if max_val - min_val < 1e-6:
        return 0.0
    return (score - min_val) / (max_val - min_val)

def train_isolation_forest(features, contamination=0.1):
    """ Train Isolation Forest & return normalized score for last row """
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(features)
    clf = IsolationForest(contamination=contamination, random_state=42)
    clf.fit(scaled)
    scores = -clf.decision_function(scaled)
    return normalize(scores[-1], scores.min(), scores.max())

def safe_train_if_enough_data(features_df, min_rows=10):
    if len(features_df) < min_rows:
        return 0.0
    return train_isolation_forest(features_df)

# ================================
# Kickback Scheme Detection
# ================================

def kickback_scheme(df):
    """ Highly optimized: no merges, no NetworkX, minimal groupby """
    scaler = MinMaxScaler()
    last_row = df.iloc[-1]
    try:
        historical_kickback_data = df['kickback'][:-1].values
    except:
        historical_kickback_data = np.array([0.0])

    if 'Vendor' in df.columns:
        # Count unique patients for this (provider_id, Vendor)
        group_counts = df.groupby(['provider_id', 'Vendor'])['patient_id'].nunique()
        unique_patient_count = group_counts.get((last_row['provider_id'], last_row['Vendor']), 0)

        # Scale using MinMax
        scaled = scaler.fit_transform(group_counts.values.reshape(-1, 1)).flatten()
        kickback_pattern = scaled[
            np.where(group_counts.index == (last_row['provider_id'], last_row['Vendor']))[0][0]
        ] if (last_row['provider_id'], last_row['Vendor']) in group_counts.index else 0.0

        # Network score — fast version: degree centrality = (# unique Vendors connected) / (total Vendors - 1)
        unique_connections = df[df['provider_id'] == last_row['provider_id']]['Vendor'].nunique()
        possible_connections = df['Vendor'].nunique() - 1
        network_score = unique_connections / possible_connections if possible_connections > 0 else 0.0

    else:
        group_counts = df.groupby(['provider_id', 'patient_id']).size()
        visit_count = group_counts.get((last_row['provider_id'], last_row['patient_id']), 0)

        scaled = scaler.fit_transform(group_counts.values.reshape(-1, 1)).flatten()
        kickback_pattern = scaled[
            np.where(group_counts.index == (last_row['provider_id'], last_row['patient_id']))[0][0]
        ] if (last_row['provider_id'], last_row['patient_id']) in group_counts.index else 0.0

        network_score = 0.0

    fraud_signal = kickback_pattern + network_score

    all_signals = historical_kickback_data.tolist()
    all_signals.append(fraud_signal)  # same offset for normalization
    score = normalize(fraud_signal, min(all_signals), max(all_signals))
    
    # update last row's kickback value
    df.at[df.index[-1], 'kickback'] = fraud_signal
    
    return score

# ================================
# Multiple Unnecessary Services
# ================================

def multiple_unnecessary_services(df):
    """ Detect redundant services using Isolation Forest """
    
    historical_multiple_unnecessary_features_df = df[['num_services', 'redundant', 'avg_compatibility', 'duplicate']][:-1]
    
    # The current df contains only new data (or a batch), so:
    last_row = df.iloc[-1]
    
    # Get the group for last row
    last_group_key = (last_row['patient_id'], last_row['provider_id'], last_row['service_date'])
    group = df[
        (df['patient_id'] == last_group_key[0]) &
        (df['provider_id'] == last_group_key[1]) &
        (df['service_date'] == last_group_key[2])
    ]
    
    services = group['cpt_code'].tolist()
    dx = group['icd_code'].iloc[0]
    num_services = len(services)
    redundant = sum(1 for pair in incompatible_pairs if all(s in services for s in pair))
    avg_compatibility = np.mean([
        1.0 if s in diagnosis_service_map.get(dx, []) else 0.0 for s in services
    ])
    duplicate = int(len(services) != len(set(services)))
    
    new_features = pd.DataFrame(
        [[num_services, redundant, avg_compatibility, duplicate]],
        columns=['num_services', 'redundant', 'avg_compatibility', 'duplicate']
    )

    all_features = pd.concat([historical_multiple_unnecessary_features_df, new_features], ignore_index=True)

    score = safe_train_if_enough_data(all_features)
       
    #update last row's feature values
    df.loc[df.index[-1], ['num_services', 'redundant', 'avg_compatibility', 'duplicate']] =  [num_services, redundant, avg_compatibility, duplicate]
    return score

# ================================
# Unnecessary Lab Tests Detection
# ================================

def unnecessary_lab_tests_completed(df):
    
    """Detect redundant lab tests: only compute features for last row"""

    df['service_date'] = pd.to_datetime(df['service_date'])
    last_row = df.iloc[-1]
    
    historical_unnecessary_lab_features_df = df[['freq_30d', 'redundant_flag', 'overused_provider', 'low_justification',
            'guideline']][:-1]
    
    # --- Compute features for last row ---
    # Compatibility
    compatibility = compatible_map.get(
        (last_row['icd_code'], last_row['cpt_code']),
        np.random.uniform(0.1, 0.5)
    )
    guideline = int(compatibility >= 0.6)
    
    # Test stats
    patient_id = last_row['patient_id']
    cpt_code = last_row['cpt_code']
    service_date = last_row['service_date']
    
    past = df[
        (df['patient_id'] == patient_id) &
        (df['cpt_code'] == cpt_code) &
        (df['service_date'] < service_date)
    ]
    freq_30d = past[
        past['service_date'] >= service_date - pd.Timedelta(days=30)
    ].shape[0]
    
    if not past.empty:
        recent_days = (service_date - past['service_date'].max()).days
    else:
        recent_days = np.nan
    
    redundant_flag = int(recent_days < 7) if not np.isnan(recent_days) else 0
    
    # Overused provider
    provider_counts = df['provider_id'].value_counts()
    provider_rank = provider_counts.rank(ascending=False).get(last_row['provider_id'], np.nan)
    overused_provider = int(provider_rank < 10) if not np.isnan(provider_rank) else 0
    
    low_justification = int(compatibility < 0.3)
    
    # --- Build new features row ---
    new_features = pd.DataFrame(
        [[
            freq_30d,
            redundant_flag,
            overused_provider,
            low_justification,
            guideline
        ]],
        columns=[
            'freq_30d',
            'redundant_flag',
            'overused_provider',
            'low_justification',
            'guideline'
        ]
    ).fillna(0).infer_objects(copy=False)
    
    # --- Combine with historical features ---
    all_features = pd.concat([historical_unnecessary_lab_features_df, new_features], ignore_index=True)
    
    #update last row's feature values
    df.loc[df.index[-1], ['freq_30d', 'redundant_flag', 'overused_provider', 'low_justification',
            'guideline']] =  [freq_30d, redundant_flag, overused_provider, low_justification, guideline]
    
    return safe_train_if_enough_data(all_features)
       

# ================================
# Upcoding Service Detection
# ================================

def up_coding_service(df):
    """ Detect upcoding risk """

    last_row = df.iloc[-1]
    historical_upcoading_features_df = df[['severity_ratio', 'scope_violation', 'age_flag']][:-1]

    # Provider scope
    provider_id = last_row['provider_id']
    cpt_code = last_row['cpt_code']
    role = provider_roles.get(provider_id, '')
    scope_allowed = allowed_roles.get(cpt_code, [])
    provider_scope = 1.0 if role in scope_allowed else 0.0

    # Diagnosis & service severity
    icd_code = last_row['icd_code']
    dx_severity = diagnosis_severity.get(icd_code, 0.5)
    svc_complexity = service_severity.get(cpt_code, 0.5)
    severity_ratio = abs(svc_complexity - dx_severity)

    # Scope violation
    scope_violation = int(provider_scope < 0.3)

    # Age flag
    patient_age = last_row.get('patient_age', 45)
    age_flag = int((patient_age < 18) and (icd_code == 'ICD3'))

    # Combine new features
    new_features = pd.DataFrame(
        [[severity_ratio, scope_violation, age_flag]],
        columns=['severity_ratio', 'scope_violation', 'age_flag']
    )

    # Combine with historical
    all_features = pd.concat([historical_upcoading_features_df, new_features], ignore_index=True)
    
    #update last row's feature values
    df.loc[df.index[-1], ['severity_ratio', 'scope_violation', 'age_flag']] =  [severity_ratio, scope_violation, age_flag]
    
    return safe_train_if_enough_data(all_features)


# ================================
# Waste Detection
# ================================

def waste_detection(df):
    """ Detect waste """

    df['service_date'] = pd.to_datetime(df['service_date'])
    last_row = df.iloc[-1]
    
    historical_waste_features_df = df[['repeat_violation', 'freq_violation', 'over_screening', 'provider_util']][:-1]

    # --- repeat_violation ---
    patient_id = last_row['patient_id']
    cpt_code = last_row['cpt_code']
    service_date = last_row['service_date']

    past = df[
        (df['patient_id'] == patient_id) &
        (df['cpt_code'] == cpt_code) &
        (df['service_date'] < service_date)
    ].sort_values('service_date')

    if not past.empty:
        prev_date = past['service_date'].max()
        days_since = (service_date - prev_date).days
    else:
        days_since = np.nan

    repeat_violation = int(
        (cpt_code in clinical_intervals)
        and pd.notna(days_since)
        and days_since < clinical_intervals[cpt_code]
    )

    # --- freq_violation ---
    pt_visits = df[
        (df['patient_id'] == patient_id) &
        (df['cpt_code'] == cpt_code) &
        (df['icd_code'] == last_row['icd_code'])
    ].shape[0]

    freq_violation = int(
        (cpt_code, last_row['icd_code']) in cpt_icd_frequency
        and pt_visits > cpt_icd_frequency[(cpt_code, last_row['icd_code'])]
    )

    # --- over_screening ---
    if cpt_code in screening_cpts:
        screen_count = df[
            (df['patient_id'] == patient_id) &
            (df['cpt_code'] == cpt_code)
        ].shape[0]
    else:
        screen_count = 0

    over_screening = int(screen_count > 1)

    # --- provider_util ---
    provider_id = last_row['provider_id']
    provider_daily = df[
        (df['provider_id'] == provider_id) &
        (df['service_date'] == service_date)
    ].shape[0]

    # For min-max scaling, you need historical daily volumes:
    # Use your historical_features_df or other lookup table for min/max
    # Here’s a simple version:
    historical_daily_volumes = historical_waste_features_df['provider_util'].tolist()
    all_daily_volumes = historical_daily_volumes + [provider_daily]

    scaler = MinMaxScaler()
    provider_util_scaled = scaler.fit_transform(
        np.array(all_daily_volumes).reshape(-1, 1)
    ).flatten()[-1]

    # --- Final features for last row ---
    new_features = pd.DataFrame(
        [[repeat_violation, freq_violation, over_screening, provider_util_scaled]],
        columns=['repeat_violation', 'freq_violation', 'over_screening', 'provider_util']
    )

    # --- Combine with historical ---
    all_features = pd.concat([historical_waste_features_df, new_features], ignore_index=True).fillna(0).infer_objects()
    
    # update last row's feature values
    df.loc[df.index[-1], ['repeat_violation', 'freq_violation', 'over_screening', 'provider_util']] =  [repeat_violation, freq_violation, over_screening, provider_util_scaled]
    return safe_train_if_enough_data(all_features)


# ================================
# Abuse Detection 
# ================================

def abuse_detection(df):
    """ Detect abuse """
    
    df['service_date'] = pd.to_datetime(df['service_date'])
    last_row = df.iloc[-1]
    
    historical_abuse_features_df = df[['visit_count', 'repeat_same_service', 'provider_util', 'high_cost_flag']][:-1]

    patient_id = last_row['patient_id']
    provider_id = last_row['provider_id']
    cpt_code = last_row['cpt_code']
    service_date = last_row['service_date']

    # --- visit_count for patient ---
    visit_count = df[df['patient_id'] == patient_id].shape[0]

    # --- high_cost_flag ---
    high_cost_flag = int(cpt_code in ['High'])

    # --- repeat_same_service ---
    past_same_service = df[
        (df['patient_id'] == patient_id) &
        (df['cpt_code'] == cpt_code) &
        (df['service_date'] < service_date)
    ]

    if not past_same_service.empty:
        prev_service_date = past_same_service['service_date'].max()
        days_since = (service_date - prev_service_date).days
    else:
        days_since = np.nan

    repeat_same_service = int(
        pd.notna(days_since) and days_since < 30
    )

    # --- provider_util ---
    daily_volume = df[
        (df['provider_id'] == provider_id) &
        (df['service_date'] == service_date)
    ].shape[0]

    # Combine with historical provider daily volumes for scaling
    historical_daily_volumes = historical_abuse_features_df['provider_util'].tolist()
    all_daily_volumes = historical_daily_volumes + [daily_volume]

    scaler = MinMaxScaler()
    provider_util_scaled = scaler.fit_transform(
        np.array(all_daily_volumes).reshape(-1, 1)
    ).flatten()[-1]

    # --- Final features for last row ---
    new_features = pd.DataFrame(
        [[visit_count, repeat_same_service, provider_util_scaled, high_cost_flag]],
        columns=['visit_count', 'repeat_same_service', 'provider_util', 'high_cost_flag']
    )

    # --- Combine with historical ---
    all_features = pd.concat([historical_abuse_features_df, new_features], ignore_index=True).fillna(0).infer_objects()

    # update last row's feature values
    df.loc[df.index[-1], ['visit_count', 'repeat_same_service', 'provider_util', 'high_cost_flag']] =  [visit_count, repeat_same_service, provider_util_scaled, high_cost_flag]
    return safe_train_if_enough_data(all_features)
    

