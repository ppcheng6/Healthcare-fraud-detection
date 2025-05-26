import pandas as pd
from datetime import datetime, timedelta

def to_timestamp(row):
    try:
        return datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M")
    except:
        return datetime.strptime(f"{row['Date']} {row['Time']}", "%Y-%m-%d %H:%M:%S")

# Helper: Filter historical data within N minutes of event
def filter_time_window(df, ref_time, minutes=60):
    df['Timestamp'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    start = ref_time - timedelta(minutes=minutes)
    end = ref_time + timedelta(minutes=minutes)
    return df[(df['Timestamp'] >= start) & (df['Timestamp'] <= end)]

# ===========================
# Tier 2 Historical Checkers
# ===========================

def check_duplicate_service(history_df, row):
    """Detects same patient, provider, service on same day"""
    return history_df[
        (history_df['Patient ID'] == row['Patient ID']) &
        (history_df['Provider ID'] == row['Provider ID']) &
        (history_df['Type of service'] == row['Type of service']) &
        (history_df['Date'] == row['Date'])
    ].shape[0] > 1

def check_high_frequency(history_df, row, max_count=4, window_minutes=60):
    """Detects excessive similar services in short time window"""
    event_time = to_timestamp(row)
    recent = filter_time_window(history_df, event_time, minutes=window_minutes)
    return recent[
        (recent['Provider ID'] == row['Provider ID']) &
        (recent['Type of service'] == row['Type of service']) &
        (recent['Patient ID'] == row['Patient ID'])
    ].shape[0] > max_count

def check_location_overlap(history_df, row, threshold_minutes=15):
    """Detects same provider at different locations within a short time"""
    event_time = to_timestamp(row)
    relevant = history_df[history_df['Provider ID'] == row['Provider ID']]
    for _, past in relevant.iterrows():
        past_time = to_timestamp(past)
        if past['Location'] != row['Location']:
            if abs((event_time - past_time).total_seconds() / 60) <= threshold_minutes:
                return True
    return False

def check_referral_abuse(history_df, row):
    """Detects back-to-back referrals from same provider"""
    if 'Referrer ID' not in row or pd.isna(row['Referrer ID']):
        return False

    referrer = row['Referrer ID']
    patient = row['Patient ID']
    recent_referrals = history_df[
        (history_df['Referrer ID'] == referrer) &
        (history_df['Patient ID'] == patient)
    ]
    return recent_referrals.shape[0] > 2  # arbitrary threshold

def check_service_expansion(history_df, row):
    """Detects providers stretching services over multiple unnecessary days"""
    past_services = history_df[
        (history_df['Patient ID'] == row['Patient ID']) &
        (history_df['Type of service'] == row['Type of service'])
    ]
    if past_services.empty:
        return False
    first = pd.to_datetime(past_services['Date'].min())
    last = pd.to_datetime(past_services['Date'].max())
    return (last - first).days > 5  # e.g., more than 5-day window

# =======================
# Run all Tier 2 rules
# =======================
def run_tier2_checks(row, history_df):
    alerts = []

    if check_duplicate_service(history_df, row):
        alerts.append("Duplicate billing detected")

    if check_high_frequency(history_df, row):
        alerts.append("High frequency of same service in short time")

    if check_location_overlap(history_df, row):
        alerts.append("Location/time conflict for provider")

    if check_referral_abuse(history_df, row):
        alerts.append("Potential referral abuse")

    if check_service_expansion(history_df, row):
        alerts.append("Suspicious service extension across days")

    return alerts
