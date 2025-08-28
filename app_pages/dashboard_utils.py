import pandas as pd
import numpy as np
import streamlit as st
import tempfile
from pyvis.network import Network
import networkx as nx
import re

# ===============================
# 🧠 Trend & Drift Score Caching
# ===============================

@st.cache_data(show_spinner="Grouping fraud trends...")
def compute_trends(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes average fraud scores over time for trend analysis.

    Args:
        df: Input DataFrame with 'Time' and 'fraud_score' columns.

    Returns:
        DataFrame with datetime-parsed 'Time' and average fraud score per time.
    """
    if df.empty or "Time" not in df.columns or "fraud_score" not in df.columns:
        return pd.DataFrame()

    # Ensure fraud_score is numeric
    df = df.copy()
    df["fraud_score"] = pd.to_numeric(df["fraud_score"], errors="coerce")

    trends_df = df.groupby("Time")["fraud_score"].mean().reset_index()
    trends_df["Time"] = pd.to_datetime(trends_df["Time"], errors="coerce")

    return trends_df.dropna(subset=["Time", "fraud_score"])



@st.cache_data(show_spinner="Grouping drift scores...")
def compute_drift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes average drift scores per date.

    Args:
        df: DataFrame with 'Date' and 'DriftScore'.

    Returns:
        Cleaned DataFrame with parsed dates and drift scores.
    """
    drift_df = df.groupby("Date")["DriftScore"].mean().reset_index()
    drift_df["Date"] = pd.to_datetime(drift_df["Date"], errors="coerce")
    return drift_df.dropna(subset=["Date"])

# ===============================
# 📊 Robust Statistics
# ===============================

def robust_average(df: pd.DataFrame, col: str) -> float:
    """
    Calculates a robust average excluding the top 0.1% extreme values.

    Args:
        df: Input DataFrame.
        col: Column to compute average on.

    Returns:
        Float: robust average.
    """
    if df.empty or col not in df.columns:
        return 0.0
    threshold = df[col].quantile(0.999)
    return df.loc[df[col] <= threshold, col].mean()

# ===============================
# ⚠️ High-Impact Filter
# ===============================

@st.cache_data(show_spinner="Filtering high-impact cases...")
def filter_high_impact(df: pd.DataFrame, amount_thresh: float, institutional_flag: str) -> pd.DataFrame:
    """
    Filters cases with either high claim amounts or institutional provider flags.

    Args:
        df: Input dataset.
        amount_thresh: Threshold to filter high-dollar cases.
        institutional_flag: Provider type/category to match (case insensitive).

    Returns:
        Combined filtered DataFrame (unique).
    """
    high_dollar_df = df[df["Amount"] > amount_thresh] if "Amount" in df.columns else pd.DataFrame()
    
    provider_col = next((col for col in ["Provider Type", "Provider Category"] if col in df.columns), None)
    institutional_df = df[df[provider_col].str.lower() == institutional_flag.lower()] if provider_col else pd.DataFrame()
    
    return pd.concat([high_dollar_df, institutional_df]).drop_duplicates()

# ===============================
# 🚨 Edge & Anomaly Detection
# ===============================

@st.cache_data(show_spinner="Detecting Edge/Anomaly fraud cases...")
def detect_fraud_escalations(
    df: pd.DataFrame,
    fraud_score_cols: list,
    edge_threshold: float = 0.85,
    anomaly_threshold: float = 0.7,
    per_score_thresholds: dict = None
) -> pd.DataFrame:
    """
    Flags fraud cases with high edge or anomaly scores.

    Args:
        df: Input DataFrame.
        fraud_score_cols: List of fraud-related score columns.
        edge_threshold: Threshold for extreme outliers.
        anomaly_threshold: Threshold for moderate anomalies.
        per_score_thresholds: Optional per-score thresholds.

    Returns:
        DataFrame with escalation labels and reasons.
    """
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

# ===============================
# 🕸️ Safe Network Graph Creation
# ===============================

def create_network_graph(dataset: pd.DataFrame) -> str:
    """
    Creates an interactive network graph of referrals using pyvis.

    Args:
        dataset: DataFrame with 'Provider ID' and 'Referral' columns.

    Returns:
        Path to the temporary HTML file or None.
    """
    if dataset.empty or not {"Provider ID", "Referral"}.issubset(dataset.columns):
        return None

    G = nx.Graph()
    for _, row in dataset.dropna(subset=["Referral", "Provider ID"]).iterrows():
        provider = str(row["Provider ID"]).strip()
        referral = str(row["Referral"]).strip()
        if provider and referral:   # avoid empty strings
            G.add_edge(provider, referral)

    if G.number_of_edges() == 0:
        return None

    net = Network(height="500px", width="100%", notebook=False)
    net.from_nx(G)
    net.force_atlas_2based()
    net.show_buttons(filter_=['physics'])

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    net.write_html(tmp.name)
    tmp.flush()
    return tmp.name


# ===============================
# 📥 Safe CSV Download
# ===============================

def download_csv(df: pd.DataFrame, label: str, filename: str):
    """
    Renders a safe download button in Streamlit for DataFrames.

    Args:
        df: DataFrame to export.
        label: Button label.
        filename: Filename for downloaded CSV.
    """
    if not df.empty:
        st.download_button(
            label=label,
            data=df.to_csv(index=False),
            file_name=filename,
            mime="text/csv"
        )
    else:
        st.info("No data to download.")

# ===============================
# ✅ QA Metrics for CP Oversight
# ===============================

def calculate_qa_cp_metrics(dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates QA oversight metrics for CP validation.

    Flags entries as correct/incorrect based on known labels.

    Args:
        dataset: Input dataset with 'frauds' column.
        
    Returns:
        Modified dataset with 'Is_Correct', 'Error Category', and 'CP' flag.
    """
    for i in range(len(dataset)):
        
        if dataset.loc[i, "FraudType"] !="Valid":
            dataset.loc[i, "Is_Correct"] = dataset.loc[i, "FraudType"] in dataset.loc[i, "frauds"]
        else:
            dataset.loc[i, "Is_Correct"] = not(dataset.loc[i, "FraudType"] in dataset.loc[i, "frauds"])
        
    dataset["CP"] = 1
    dataset["Error Category"] = dataset["Is_Correct"].apply(
        lambda x: "No Error" if x else "Incorrect Fraud Label"
    )
    return dataset



def _qa_norm(x):
    """Lowercase, strip, convert NaN/None to empty string."""
    return "" if pd.isna(x) else str(x).strip().lower()

def _qa_tokenize_frauds(fr):
    """
    Normalize 'frauds' to a set of tokens for exact matching.
    Accepts list/tuple/set OR a delimited string (commas/semicolons/pipes).
    """
    if isinstance(fr, (list, tuple, set)):
        return {_qa_norm(t) for t in fr if pd.notna(t)}
    if isinstance(fr, str):
        parts = [p for p in re.split(r"[;,|]", fr) if p.strip()]
        return {_qa_norm(p) for p in parts}
    return set()

def compute_confusion_metrics(
    dataset: pd.DataFrame,
    fraud_label_col: str = "FraudType",
    fraud_category_col: str = "FraudType",
    frauds_col: str = "frauds",
):
    """
    Compute TP/TN/FP/FN + precision/recall/F1/accuracy based on:
      - ActualPositive: Fraud Label == 'Invalid' (case-insensitive)
      - PredictedPositive: Fraud Category is present in 'frauds'

    Returns:
        metrics (dict): {'TP','TN','FP','FN','precision','recall','f1','accuracy'}
        df (pd.DataFrame): copy of input with PredictedPositive, ActualPositive columns added
    """
    df = dataset.copy()

    # Validate required columns
    missing = [c for c in [fraud_label_col, fraud_category_col, frauds_col] if c not in df.columns]
    if missing:
        # Return zeros and pass-through dataframe if columns are missing
        metrics = dict(TP=0, TN=0, FP=0, FN=0, precision=0.0, recall=0.0, f1=0.0, accuracy=0.0)
        return metrics, df
   
    """
    for k in range(len(df)):
        
        if df.loc[k, fraud_category_col] in df.loc[k, frauds_col]:
            df.loc[k, "PredictedPositive"] = True
        else:
            df.loc[k, "PredictedPositive"] = False
    
        if df.loc[k, fraud_label_col] == "Valid":
            df.loc[k, "ActualPositive"] = False
        else:
            df.loc[k, "ActualPositive"] = True
    """
    # Vectorized PredictedPositive: value in row-wise collection
    tmp = df[[fraud_category_col, frauds_col]].explode(frauds_col, ignore_index=False)
    
    # Handle NaNs cleanly (optional; otherwise NaNs never match anyway)
    tmp = tmp.dropna(subset=[fraud_category_col, frauds_col])
    
    pred = (tmp[fraud_category_col] == tmp[frauds_col]).groupby(level=0).any()
    
    # Assign back, filling rows that had empty/NaN collections with False
    df["PredictedPositive"] = pred.reindex(df.index, fill_value=False)
    
    # Vectorized ActualPositive
    df["ActualPositive"] = df[fraud_label_col].ne("Valid")
   
    df["ActualPositive"] = df["ActualPositive"].astype(bool)        
    df["PredictedPositive"] = df["PredictedPositive"].astype(bool)   
    
    # Confusion counts
    TP = int((df["PredictedPositive"] &  df["ActualPositive"]).sum())
    TN = int((~df["PredictedPositive"] & ~df["ActualPositive"]).sum())
    FP = int((df["PredictedPositive"] & ~df["ActualPositive"]).sum())
    FN = int((~df["PredictedPositive"] &  df["ActualPositive"]).sum())

    # Metrics (safe divisions)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy  = (TP + TN) / len(df) if len(df) else 0.0

    metrics = dict(
        TP=TP, TN=TN, FP=FP, FN=FN,
        precision=precision, recall=recall, f1=f1, accuracy=accuracy
    )
    return metrics, df

def compute_per_category_confusion(
    dataset: pd.DataFrame,
    fraud_label_col: str = "FraudType",
    fraud_category_col: str = "FraudType",
    frauds_col: str = "frauds",
) -> pd.DataFrame:
    """
    Per-category confusion metrics computed ONLY within rows of that category.
    - ActualPositive: Fraud Label == 'Invalid' (case-insensitive)
    - PredictedPositive: category is present in 'frauds'
    """
    # Reuse global computation to ensure we have the helpers/columns if available
    _, df = compute_confusion_metrics(dataset, fraud_label_col, fraud_category_col, frauds_col)

    # Pre-normalize category + label once
    df["_cat_norm"] = (
        df[fraud_category_col]
        .astype(str).str.strip().str.lower()
        if fraud_category_col in df.columns else ""
    )
    df["_label_invalid"] = (
        df[fraud_label_col].apply(_qa_norm) != "valid"
        if fraud_label_col in df.columns else False
    )

    cats = sorted([c for c in df["_cat_norm"].dropna().unique().tolist() if c != ""])
    df_valid = df[df["_cat_norm"] == "valid"].copy()

    rows = []
    for cat in cats:
        if cat == "valid":
            continue
        # 🔒 Restrict to rows that satisfy category == cat
        df_cat = df[df["_cat_norm"] == cat].copy()
        n_cat = len(df_cat)
        n_valid = len(df_valid)
        if n_cat == 0:
            continue

        #prediction for valid data
        pred_pos1 = df_valid.apply(lambda r: cat in _qa_tokenize_frauds(r.get(frauds_col, [])), axis=1) 
        # Predicted positive within-cat: cat ∈ fra uds
        pred_pos2 = df_cat.apply(lambda r: cat  in _qa_tokenize_frauds(r.get(frauds_col, [])), axis=1)
        
        pred_pos = pd.concat([pred_pos1, pred_pos2], ignore_index=True)         
        
        # Actual negative  for valid data
        act_pos1 = df_valid["_label_invalid"]
        # Actual positive within-cat: label == "invalid"
        act_pos2 = df_cat["_label_invalid"] 
        
        act_pos = pd.concat([act_pos1, act_pos2], ignore_index=True)

        tp = int(((pred_pos == True)  & (act_pos == True)).sum())
        tn = int(((pred_pos == False) & (act_pos == False)).sum())
        fp = int(((pred_pos == True)  & (act_pos == False)).sum())
        fn = int(((pred_pos == False) & (act_pos == True)).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc  = (tp + tn) / (n_cat + n_valid)

        rows.append({
            "Fraud Category": cat or "(blank)",
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "Accuracy": round(acc, 4),
            "Support": n_cat + n_valid,
        })

    return pd.DataFrame(rows).sort_values(["F1", "Recall", "Precision"], ascending=False)

