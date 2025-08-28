import streamlit as st
import pandas as pd

from backend.storage_sqlite import store_Audit
from components.result_display import show_detailed_result
from backend.auth import show_user_info
from app_pages.dashboard_utils import calculate_qa_cp_metrics

import matplotlib.pyplot as plt
import seaborn as sns

# Dashboard sections
from backend.controllers.mid import my_queue, t2_analysis, qa_cp_oversight, review_dataset


def render(dataset: pd.DataFrame, history_df: pd.DataFrame):
    """
    Renders the Mid-Level Analyst Dashboard for reviewing escalated datasets,
    assessing QA of CP decisions, and analyzing deeper patterns in claim history.

    Args:
        dataset (pd.DataFrame): The enriched dataset including fraud alerts/scores.
        history_df (pd.DataFrame): The raw historical claim-level data.
    """

    # === Title and Auth Info ===
    st.title("🔍 Mid-Level Dashboard")
    show_user_info()
    username = st.session_state.get("username", "Unknown User")

    # === Navigation Sidebar ===
    with st.sidebar:
        st.header("📂 Navigation")
        section = st.radio(
            "Go to Section",
            ["My Queue", "T2 Analysis", "QA Metrics & CP Oversight", "Dataset Review"]
        )

    # === Validate Required Columns ===
    if "T2_flagged" not in dataset.columns:
        st.error("❌ Missing 'T2_flagged' column.")
        st.stop()

    # === Apply Mid-Level Access Filters ===
    mid_df = dataset[
        (dataset["T1_flagged"] == 1) |
        (dataset["T2_flagged"] == 1)
    ].copy()

    if mid_df.empty:
        st.info("✅ No datasets to review.")
        return
    # === Optional Cleanup for Display ===
    columns_to_drop = [
        'Fraud Category', 'pattern_scores',
        'AI_kickback_scheme_fraud_score',
        'AI_multiple_unnecessary_services_fraud_score',
        'AI_unnecessary_lab_fraud_score',
        'AI_up_coding_fraud_score',
        'AI_waste_score', 'AI_abuse_score',
        't1_score', 't1_alerts', 'Fraud Label'
    ]

    mid_df = mid_df.drop(columns=[col for col in columns_to_drop if col in mid_df.columns])
 
    # === Route to Appropriate Section ===
    if section == "My Queue":
         my_queue.render(mid_df, username)

    elif section == "T2 Analysis":
        t2_analysis.render(mid_df)

    elif section == "QA Metrics & CP Oversight":
        qa_cp_oversight.render(dataset)

    elif section == "Dataset Review":
        review_dataset.render(mid_df, dataset, history_df, username)
