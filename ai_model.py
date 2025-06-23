import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
import networkx as nx
from data_set import diagnosis_service_map, screening_cpts, clinical_intervals
from data_set import low_severity_dx, cpt_icd_frequency, compatible_map

def kickback_scheme(df_, row):
    df = df_.copy()

    # Prepare and append the new row
    row_ = {
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time', None),
        'Location': row.get('Location', None),
        'Diagnosis': row['Diagnosis'],
        'Type of service': row['Type of service']
    }

    df = pd.concat([df, pd.DataFrame([row_])], ignore_index=True)

    # Rename columns
    df.rename(columns={
        'Patient ID': 'patient_id',
        'Provider ID': 'primary_provider_id',
        'Diagnosis': 'pp_icd_code',
        'Type of service': 'sp_cpt_code',
        'Date': 'service_date'
    }, inplace=True)

    # Simulate 'secondary_provider_id'
    provider_pool = df['primary_provider_id'].unique()
    df['secondary_provider_id'] = df['primary_provider_id'].apply(
        lambda x: np.random.choice([p for p in provider_pool if p != x]) if len(provider_pool) > 1 else x
    )

    # Updated ICD–CPT Mapping (more realistic)
    icd_cpt_mapping = diagnosis_service_map

    # Kickback pattern risk score
    pair_counts = df.groupby(['primary_provider_id', 'secondary_provider_id'])['patient_id'].nunique().reset_index()
    pair_counts.columns = ['primary_provider_id', 'secondary_provider_id', 'unique_patient_count']
    scaler = MinMaxScaler()
    pair_counts['kickback_pattern_risk_score'] = scaler.fit_transform(pair_counts[['unique_patient_count']])
    df = df.merge(pair_counts, on=['primary_provider_id', 'secondary_provider_id'], how='left')

    # Request-referral consistency score (uses updated ICD–CPT mapping)
    df['request_referral_consistency_score'] = df.apply(
        lambda r: 1.0 if r['sp_cpt_code'] in icd_cpt_mapping.get(r['pp_icd_code'], []) else 0.0,
        axis=1
    )

    # Anomalous network score
    G = nx.DiGraph()
    G.add_edges_from(zip(df['primary_provider_id'], df['secondary_provider_id']))
    centrality = nx.degree_centrality(G)
    df['anomalous_provider_network_score'] = df['primary_provider_id'].map(centrality)

    # Composite fraud signal
    df['fraud_signal_raw'] = (
        df['kickback_pattern_risk_score'] +
        df['request_referral_consistency_score'] +
        df['anomalous_provider_network_score']
    )

    mean_score = df['fraud_signal_raw'].mean()
    std_score = df['fraud_signal_raw'].std()
    threshold = mean_score + 2 * std_score
    df['is_kickback_fraud'] = df['fraud_signal_raw'] > threshold

    score = df.iloc[-1]['fraud_signal_raw']
    min_score = df['fraud_signal_raw'].min()
    max_score = df['fraud_signal_raw'].max()
    normalized_score = (score - min_score) / (max_score - min_score + 1e-6)

    return float(normalized_score)
    

def multiple_unnecessary_services(df_, row):
    df = df_.copy()

    # Prepare new row
    new_row = {
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time'),
        'Location': row.get('Location'),
        'Diagnosis': row['Diagnosis'],
        'Type of service': row['Type of service']
    }

    new_row_df = pd.DataFrame([new_row])
    df_full = pd.concat([df, new_row_df], ignore_index=True)

    # Rename columns
    df_full.rename(columns={
        'Patient ID': 'patient_id',
        'Provider ID': 'provider_id',
        'Diagnosis': 'icd_code',
        'Type of service': 'cpt_code',
        'Date': 'service_date'
    }, inplace=True)

    # Feature engineering
    df_full['service_count'] = df_full.groupby(['patient_id', 'service_date'])['cpt_code'].transform('count')
    df_full['unique_services_count'] = df_full.groupby(['patient_id', 'service_date'])['cpt_code'].transform('nunique')

    # Extract features
    features = df_full[['service_count', 'unique_services_count']].astype(float)

    # Scale
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    # Train only on historical data (excluding new row)
    clf = IsolationForest(contamination=0.15, random_state=42)
    clf.fit(features_scaled[:-1])  # exclude last row

    # Score the new row
    score = -clf.decision_function([features_scaled[-1]])[0]  # higher = more anomalous

    # Map to [0, 1] with predefined min/max ranges
    # You can use historical decision_function ranges for this
    threshold_low = 0.1   # Normal
    threshold_high = 0.6  # Very anomalous

    if score <= threshold_low:
        return 0.0  # Normal
    elif score >= threshold_high:
        return 1.0  # Very anomalous
    else:
        # Linear scale between thresholds
        return (score - threshold_low) / (threshold_high - threshold_low)
    
def unnecessary_lab_tests_completed(df_, row):
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.ensemble import IsolationForest

    df = df_.copy()

    # Prepare new row
    new_row = {
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time'),
        'Location': row.get('Location'),
        'Diagnosis': row['Diagnosis'],
        'Type of service': row['Type of service']
    }

    new_row_df = pd.DataFrame([new_row])
    df_full = pd.concat([df, new_row_df], ignore_index=True)

    # Rename columns
    df_full.rename(columns={
        'Patient ID': 'patient_id',
        'Provider ID': 'provider_id',
        'Diagnosis': 'diagnosis_code',
        'Type of service': 'service_code',
        'Date': 'service_date'
    }, inplace=True)

    df_full['service_date'] = pd.to_datetime(df_full['service_date'])

    # Provider volume rank
    provider_rank = df_full['provider_id'].value_counts().rank(ascending=False).to_dict()
    df_full['provider_test_volume_rank'] = df_full['provider_id'].map(provider_rank).astype(int)

    # Compatibility score
    df_full['procedure_diagnosis_compatibility_score'] = df_full.apply(
        lambda r: compatible_map.get(
            (r['diagnosis_code'], r['service_code']),
            np.round(np.random.uniform(0.1, 0.5), 2)
        ), axis=1
    )

    # In-guideline flag
    df_full['is_test_in_guideline'] = (df_full['procedure_diagnosis_compatibility_score'] >= 0.6).astype(int)

    # Calculate test frequency and recency
    def test_stats(r):
        patient_id = r['patient_id']
        service_code = r['service_code']
        current_date = r['service_date']
        past = df_full[
            (df_full['patient_id'] == patient_id) &
            (df_full['service_code'] == service_code) &
            (df_full['service_date'] < current_date)
        ]
        freq_30d = past[past['service_date'] >= current_date - pd.Timedelta(days=30)].shape[0]
        recent_days = (current_date - past['service_date'].max()).days if not past.empty else np.nan
        return pd.Series([freq_30d, recent_days])

    df_full[['test_frequency_30d', 'recent_test_same_type_days']] = df_full.apply(
        lambda row: test_stats(row), axis=1
    )

    # Feature engineering
    df_full['redundant_test_flag'] = (df_full['recent_test_same_type_days'] < 7).astype(int)
    df_full['overused_provider_flag'] = (df_full['provider_test_volume_rank'] < 10).astype(int)
    df_full['low_medical_justification'] = (df_full['procedure_diagnosis_compatibility_score'] < 0.3).astype(int)

    # Normalize test frequency
    df_full['test_frequency_30d'] = df_full['test_frequency_30d'].fillna(0)
    scaler = MinMaxScaler()
    df_full['scaled_test_frequency'] = scaler.fit_transform(df_full[['test_frequency_30d']])

    # Prepare feature set
    features = [
        'scaled_test_frequency',
        'redundant_test_flag',
        'overused_provider_flag',
        'low_medical_justification',
        'is_test_in_guideline'
    ]

    # Train Isolation Forest on existing data
    clf = IsolationForest(contamination=0.15, random_state=42)
    clf.fit(df_full[features][:-1])  # exclude the new row

    # Score the new row
    score = -clf.decision_function([df_full[features].iloc[-1]])[0]

    # Map to [0, 1] range
    threshold_low = 0.1   # Normal
    threshold_high = 0.6  # Highly anomalous

    if score <= threshold_low:
        return 0.0
    elif score >= threshold_high:
        return 1.0
    else:
        return (score - threshold_low) / (threshold_high - threshold_low)

    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.ensemble import IsolationForest

    df = df_.copy()

    # Append new observation
    new_row = {
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time'),
        'Location': row.get('Location'),
        'Diagnosis': row['Diagnosis'],
        'Type of service': row['Type of service']
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    # Rename for consistency
    df.rename(columns={
        'Patient ID': 'patient_id',
        'Provider ID': 'provider_id',
        'Diagnosis': 'diagnosis_code',
        'Type of service': 'service_code',
        'Date': 'service_date'
    }, inplace=True)
    df['service_date'] = pd.to_datetime(df['service_date'])

    # Provider test volume rank
    provider_volume = df['provider_id'].value_counts().rank(ascending=False).to_dict()
    df['provider_test_volume_rank'] = df['provider_id'].map(provider_volume).astype(int)

    # Compatibility score (fallback to random if not found)
    df['procedure_diagnosis_compatibility_score'] = df.apply(
        lambda r: compatible_map.get(
            (r['diagnosis_code'], r['service_code']),
            np.round(np.random.uniform(0.1, 0.5), 2)
        ), axis=1
    )

    # In-guideline flag
    df['is_test_in_guideline'] = (df['procedure_diagnosis_compatibility_score'] >= 0.6).astype(int)

    # Historical test frequency and recency
    def test_usage(r):
        past = df[
            (df['patient_id'] == r['patient_id']) &
            (df['service_code'] == r['service_code']) &
            (df['service_date'] < r['service_date'])
        ]
        freq_30d = past[past['service_date'] >= r['service_date'] - pd.Timedelta(days=30)].shape[0]
        recent_days = (r['service_date'] - past['service_date'].max()).days if not past.empty else np.nan
        return pd.Series([freq_30d, recent_days])

    df[['test_frequency_30d', 'recent_test_same_type_days']] = df.apply(test_usage, axis=1)

    # Feature flags
    df['redundant_test_flag'] = (df['recent_test_same_type_days'] < 7).astype(int)
    df['overused_provider_flag'] = (df['provider_test_volume_rank'] < 10).astype(int)
    df['low_medical_justification'] = (df['procedure_diagnosis_compatibility_score'] < 0.3).astype(int)

    # Normalize frequency
    df['test_frequency_30d'] = df['test_frequency_30d'].fillna(0)
    df['scaled_test_frequency'] = MinMaxScaler().fit_transform(df[['test_frequency_30d']])

    # Isolation Forest model
    features = [
        'scaled_test_frequency',
        'redundant_test_flag',
        'overused_provider_flag',
        'low_medical_justification',
        'is_test_in_guideline'
    ]
    model = IsolationForest(contamination=0.5, random_state=42)
    df['anomaly_flag'] = model.fit_predict(df[features])
    df['is_unnecessary_lab_test_fraud'] = df['anomaly_flag'] == -1

    # Score normalization
    scores = model.decision_function(df[features])
    score = scores[-1]
    normalized_score = (score - scores.min()) / (scores.max() - scores.min() + 1e-6)

    return float(1 - normalized_score)

    
def up_coding_serverice(df_, row):
    
    df = df_.copy()
    # Prepare and append the new row
    row_ = {
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time', None),
        'Location': row.get('Location', None),
        'Diagnosis': row['Diagnosis'],
        'Type of service': row['Type of service']
    }

    new_row_df = pd.DataFrame([row_])
    df = pd.concat([df, new_row_df], ignore_index=True)
        
    # Rename to standard column names
    df.rename(columns={
        'Patient ID': 'patient_id',
        'Provider ID': 'provider_id',
        'Diagnosis': 'icd_code',
        'Type of service': 'cpt_code'
    }, inplace=True)
    
    # Add upcoding-relevant fields
    np.random.seed(42)
    df['patient_age'] = np.random.randint(1, 90, len(df))
    df['patient_gender'] = np.random.choice(['M', 'F'], len(df))
    df['diagnosis_severity_score'] = np.clip(np.random.normal(loc=0.5, scale=0.2, size=len(df)), 0, 1)
    df['procedure_complexity_score'] = np.clip(np.random.normal(loc=0.5, scale=0.2, size=len(df)), 0, 1)
    df['provider_scope_score'] = np.random.uniform(0.0, 1.0, len(df))
    df['service_duration_minutes'] = np.random.normal(loc=30, scale=10, size=len(df))
    
    # Feature Engineering
    df['age_diagnosis_flag'] = np.where((df['patient_age'] < 18) & (df['icd_code'] == 'ICD3'), 1, 0)
    df['severity_to_complexity_ratio'] = df['procedure_complexity_score'] / (df['diagnosis_severity_score'] + 1e-6)
    df['duration_to_complexity_ratio'] = df['service_duration_minutes'] / (df['procedure_complexity_score'] + 1e-6)
    df['scope_violation_flag'] = (df['provider_scope_score'] < 0.3).astype(int)
    
    # Normalize key ratios
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(df[['severity_to_complexity_ratio', 'duration_to_complexity_ratio']])
    df[['scaled_severity_to_complexity_ratio', 'scaled_duration_to_complexity_ratio']] = scaled_features
    
    # Anomaly Detection using Isolation Forest
    features_for_model = [
        'scaled_severity_to_complexity_ratio',
        'scaled_duration_to_complexity_ratio',
        'age_diagnosis_flag',
        'scope_violation_flag'
    ]
    model = IsolationForest(contamination=0.5, random_state=42)
    df['anomaly_score'] = model.fit_predict(df[features_for_model])
    df['is_upcoding_service_fraud'] = df['anomaly_score'] == -1
    
    upcoding_service_fraud = df.iloc[-1]['is_upcoding_service_fraud']
    #return bool(upcoding_service_fraud)   
    
    scores = model.decision_function(df[features_for_model])
    score = scores[-1]
    normalized_score = (score - scores.min()) / (scores.max() - scores.min() + 1e-6)
    return float(1 - normalized_score)
    
    
def abuse_detection(df_, row):
    df = df_.copy()
    # Prepare and append the new row
    row_ = {
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time', None),
        'Location': row.get('Location', None),
        'Diagnosis': row['Diagnosis'],
        'Type of service': row['Type of service']
    }

    new_row_df = pd.DataFrame([row_])
    df = pd.concat([df, new_row_df], ignore_index=True)
    
    # Rename for consistency
    df.rename(columns={
        'Patient ID': 'patient_id',
        'Provider ID': 'provider_id',
        'Diagnosis': 'icd_code',
        'Type of service': 'cpt_code',
        'Date': 'service_date'
    }, inplace=True)
    df['service_date'] = pd.to_datetime(df['service_date'], errors='coerce')

    
    # Excessive same-day services
    same_day_counts = df.groupby(['patient_id', 'service_date'])['cpt_code'].nunique().reset_index(name='cpt_count')
    df = df.merge(same_day_counts, on=['patient_id', 'service_date'], how='left')
    df['excessive_same_day_services'] = df['cpt_count'].apply(lambda x: 1 if x > 3 else 0)
    
    # Excessive referrals (unique patients per provider/week)
    df['week'] = df['service_date'].dt.to_period('W').astype(str)
    weekly_referrals = df.groupby(['provider_id', 'week'])['patient_id'].nunique().reset_index(name='weekly_referrals')
    weekly_referrals['excessive_referrals'] = (weekly_referrals['weekly_referrals'] > 10).astype(int)
    df = df.merge(weekly_referrals[['provider_id', 'week', 'excessive_referrals']], on=['provider_id', 'week'], how='left')
    

    # If not already present, assume default 0s
    for col in ['upcoding_flag', 'modifier_abuse_flag', 'vague_dx_to_high_proc_flag', 'high_cost_low_need']:
        df[col] = 0
    
    # Unsupervised Learning (Isolation Forest)
    anomaly_features = [
        'upcoding_flag',
        'modifier_abuse_flag',
        'vague_dx_to_high_proc_flag',
        'excessive_same_day_services',
        'excessive_referrals',
        'high_cost_low_need'
    ]
    
    df[anomaly_features] = df[anomaly_features].fillna(0)
    
    iso_model = IsolationForest(contamination=0.5, random_state=42)
    df['anomaly_score'] = iso_model.fit_predict(df[anomaly_features])
    df['anomaly_score'] = df['anomaly_score'].apply(lambda x: 1 if x == -1 else 0)  # 1 = anomaly

    abuse = df.iloc[-1]['anomaly_score']
    #return bool(abuse)   
    
    scores = iso_model.decision_function(df[anomaly_features])
    score = scores[-1]
    normalized_score = (score - scores.min()) / (scores.max() - scores.min() + 1e-6)
    return float(1 - normalized_score)


def waste_detection(df_, row):
    df = df_.copy()
    # Prepare and append the new row
    row_ = {
        'Patient ID': row['Patient ID'],
        'Provider ID': row['Provider ID'],
        'Date': pd.to_datetime(row['Date']),
        'Time': row.get('Time', None),
        'Location': row.get('Location', None),
        'Diagnosis': row['Diagnosis'],
        'Type of service': row['Type of service']
    }

    new_row_df = pd.DataFrame([row_])
    df = pd.concat([df, new_row_df], ignore_index=True)
    
    
    # Rename columns
    df.rename(columns={
        'Patient ID': 'patient_id',
        'Provider ID': 'provider_id',
        'Diagnosis': 'icd_code',
        'Type of service': 'cpt_code',
        'Date': 'service_date'
    }, inplace=True)
    
    # Ensure correct data types
    df['service_date'] = pd.to_datetime(df['service_date'])
    
    
    # Repeat Test Interval Violation
    df = df.sort_values(by=['patient_id', 'cpt_code', 'service_date'])
    df['prev_date'] = df.groupby(['patient_id', 'cpt_code'])['service_date'].shift(1)
    df['days_since_last'] = (df['service_date'] - df['prev_date']).dt.days
    df['repeat_test_interval_violation'] = df.apply(
        lambda row: 1 if row['cpt_code'] in clinical_intervals and pd.notna(row['days_since_last']) and row['days_since_last'] < clinical_intervals[row['cpt_code']] else 0,
        axis=1
    )
    
    # Clinical Frequency Violation Flag
    pt_visits = df.groupby(['patient_id', 'cpt_code', 'icd_code']).size().reset_index(name='visit_count')
    df = df.merge(pt_visits, on=['patient_id', 'cpt_code', 'icd_code'], how='left')
    df['clinical_frequency_violation_flag'] = df.apply(
        lambda row: 1 if (row['cpt_code'], row['icd_code']) in cpt_icd_frequency and row['visit_count'] > cpt_icd_frequency[(row['cpt_code'], row['icd_code'])] else 0,
        axis=1
    )
    
   
    # Over Threshold Routine Screening
    screen_counts = df[df['cpt_code'].isin(screening_cpts)].groupby(['patient_id', 'cpt_code'])['service_date'].count().reset_index(name='screen_count')
    df = df.merge(screen_counts, on=['patient_id', 'cpt_code'], how='left')
    df['screen_count'] = df['screen_count'].fillna(0)
    df['over_threshold_routine_screening'] = df.apply(
        lambda row: 1 if row['cpt_code'] in screening_cpts and row['screen_count'] > 1 else 0,
        axis=1
    )
    
    # Scaled Provider Utilization
    provider_volume = df.groupby('provider_id').size().reset_index(name='daily_service_volume')
    scaler = MinMaxScaler()
    provider_volume['scaled_provider_utilization'] = scaler.fit_transform(provider_volume[['daily_service_volume']])
    df = df.merge(provider_volume[['provider_id', 'scaled_provider_utilization']], on='provider_id', how='left')
    
    # AI-Based Waste Detection (Unsupervised Learning)
    anomaly_features = ['repeat_test_interval_violation', 'over_threshold_routine_screening',
                        'clinical_frequency_violation_flag', 'scaled_provider_utilization']
    
    df[anomaly_features] = df[anomaly_features].fillna(0)
    
    iso_forest = IsolationForest(contamination=0.5, random_state=42)
    df['ai_anomaly_flag'] = iso_forest.fit_predict(df[anomaly_features])
    df['ai_anomaly_flag'] = df['ai_anomaly_flag'].apply(lambda x: 1 if x == -1 else 0)
    
    # Waste Score (manual rule-based scoring)
    df['waste_score'] = (
        10 * df['repeat_test_interval_violation'] +
        15 * df['over_threshold_routine_screening'] +
        10 * df['clinical_frequency_violation_flag'] 
       
    )
    
    # Waste Classification (top 15% rule-based)
    threshold = df['waste_score'].quantile(0.85)
    df['is_wasteful_practice'] = df['waste_score'] > threshold
    
    # Final Flag combining rule-based and AI-based detection
    df['final_waste_flag'] = ((df['ai_anomaly_flag'] == 1) | (df['is_wasteful_practice'])).astype(int)
    
    waste = df.iloc[-1]['final_waste_flag']
    #return bool(waste)   
    
    # Normalize waste_score
    waste_score = df.iloc[-1]['waste_score']
    max_waste = df['waste_score'].max()
    min_waste = df['waste_score'].min()
    rule_score_norm = (waste_score - min_waste) / (max_waste - min_waste + 1e-6)
    
    # Isolation Forest score
    scores = iso_forest.decision_function(df[anomaly_features])
    ai_score = scores[-1]
    ai_score_norm = (ai_score - scores.min()) / (scores.max() - scores.min() + 1e-6)
    
    # Combine (e.g., weighted average)
    final_score = 0.6 * (1 - ai_score_norm) + 0.4 * rule_score_norm
    return float(final_score)

    