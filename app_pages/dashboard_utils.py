# dashboard_utils.py

import pandas as pd
import numpy as np
import streamlit as st
import tempfile
from pyvis.network import Network
import networkx as nx


# === Caching groupbys ===

@st.cache_data(show_spinner="Grouping fraud trends...")
def compute_trends(df: pd.DataFrame) -> pd.DataFrame:
    trends_df = df.groupby("Time")["fraud_score"].mean().reset_index()
    trends_df["Time"] = pd.to_datetime(trends_df["Time"], errors="coerce")
    return trends_df.dropna(subset=["Time"])

@st.cache_data(show_spinner="Grouping drift scores...")
def compute_drift(df: pd.DataFrame) -> pd.DataFrame:
    drift_df = df.groupby("Date")["DriftScore"].mean().reset_index()
    drift_df["Date"] = pd.to_datetime(drift_df["Date"], errors="coerce")
    return drift_df.dropna(subset=["Date"])

# === Robust average for outlier protection ===

def robust_average(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns:
        return 0.0
    threshold = df[col].quantile(0.999)
    return df.loc[df[col] <= threshold, col].mean()

# === High-impact filter ===

@st.cache_data(show_spinner="Filtering high-impact cases...")
def filter_high_impact(df: pd.DataFrame, amount_thresh: float, institutional_flag: str) -> pd.DataFrame:
    high_dollar_df = df[df["Amount"] > amount_thresh] if "Amount" in df.columns else pd.DataFrame()
    provider_col = next((col for col in ["Provider Type", "Provider Category"] if col in df.columns), None)
    institutional_df = df[df[provider_col].str.lower() == institutional_flag] if provider_col else pd.DataFrame()
    return pd.concat([high_dollar_df, institutional_df]).drop_duplicates()

# === Improved Edge & Anomaly detection ===
@st.cache_data(show_spinner="Detecting Edge/Anomaly fraud cases...")
def detect_fraud_escalations(
    df: pd.DataFrame,
    fraud_score_cols: list,
    edge_threshold: float = 0.85,
    anomaly_threshold: float = 0.7,
    per_score_thresholds: dict = None
) -> pd.DataFrame:
    if df.empty or not all(col in df.columns for col in fraud_score_cols):
        return pd.DataFrame()

    scores = df[fraud_score_cols].fillna(0).clip(0, 1)

    if per_score_thresholds:
        high_edge_flags = pd.DataFrame({
            col: scores[col] > per_score_thresholds.get(col, edge_threshold)
            for col in fraud_score_cols
        })
    else:
        high_edge_flags = scores > edge_threshold

    high_anomaly_flags = scores > anomaly_threshold

    df = df.copy()
    df["EdgeCount"] = high_edge_flags.sum(axis=1)
    df["AnomalyCount"] = high_anomaly_flags.sum(axis=1)

    df["TriggeredEdgeScores"] = high_edge_flags.apply(
        lambda row: ", ".join([col for col, flag in row.items() if flag]), axis=1)
    df["TriggeredAnomalyScores"] = high_anomaly_flags.apply(
        lambda row: ", ".join([col for col, flag in row.items() if flag]), axis=1)

    def escalation_reason(row):
        if row["EdgeCount"] >= 3:
            return "Extreme Edge"
        elif row["EdgeCount"] >= 2:
            return "Edge"
        elif row["AnomalyCount"] >= 2:
            return "Anomaly"
        return None

    df["EscalationLevel"] = df.apply(escalation_reason, axis=1)
    df["EscalationReason"] = df.apply(
        lambda row: (
            f"Edge Scores: {row['TriggeredEdgeScores']}; "
            f"Anomaly Scores: {row['TriggeredAnomalyScores']}"
        ), axis=1
    )

    return df[df["EscalationLevel"].notna()]

# === Safe network graph ===

def create_network_graph(dataset: pd.DataFrame) -> str:
    G = nx.Graph()
    for _, row in dataset.dropna(subset=["Referral"]).iterrows():
        provider = row["Provider ID"]
        referral = row["Referral"]
        G.add_edge(provider, referral)

    if G.number_of_edges() == 0:
        return None

    net = Network(height="500px", width="100%", notebook=False)
    net.from_nx(G)
    net.force_atlas_2based()
    net.show_buttons(filter_=['physics'])

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.html')
    net.write_html(tmp.name)
    tmp.flush()
    return tmp.name

# === Safe CSV download ===

def download_csv(df: pd.DataFrame, label: str, filename: str):
    if not df.empty:
        st.download_button(
            label=label,
            data=df.to_csv(index=False),
            file_name=filename,
            mime="text/csv"
        )
    else:
        st.info("No data to download.")
    
# === Calculate aq cp metrics ===

def calculate_qa_cp_metrics(dataset: pd.DataFrame, fraud_labels: list) -> pd.DataFrame:
    """
    Calculate QA metrics for CP oversight.
    
    Adds Is_Correct and Error Category columns.
    Returns updated dataset with error rates per fraud category.
    """

    for i in range(len(dataset)):
        fraud_label = fraud_labels[int(i/40)]
        if i % 2 == 0:
            dataset.loc[i, "Is_Correct"] = fraud_label in dataset.loc[i, "frauds"]
        else:
            dataset.loc[i, "Is_Correct"] = fraud_label not in dataset.loc[i, "frauds"]

    dataset["CP"] = 1
    dataset["Error Category"] = dataset.apply(
        lambda row: "Incorrect Fraud Label" if not row["Is_Correct"] else "No Error",
        axis=1
    )
    return dataset
