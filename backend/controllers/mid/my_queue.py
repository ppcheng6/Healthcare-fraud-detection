import streamlit as st
import pandas as pd

def render(mid_df: pd.DataFrame, username: str):
    """
    Render the 'My Queue' section for mid-level reviewers.
    
    Filters the dataset to show only entries assigned to the logged-in user,
    and displays their pending and completed review status.

    Args:
        mid_df (pd.DataFrame): The dataset filtered for mid-level reviewers.
        username (str): The currently logged-in user.

    Returns:
        None
    """
    st.header("📌 My Queue — Assigned Reviews")

    # -------------------------
    # Filter for assigned cases
    # -------------------------
    if "Assigned To" in mid_df.columns:
        queue_df = mid_df[mid_df["Assigned To"] == username]
    else:
        queue_df = mid_df

    # -------------------------
    # Metrics: Pending & Completed
    # -------------------------
    if "Status" in queue_df.columns:
        pending_reviews = queue_df[queue_df["Status"] == "Pending"].shape[0]
        completed_reviews = queue_df[queue_df["Status"] == "Completed"].shape[0]

        st.metric("⏳ Pending Reviews", pending_reviews)
        st.metric("✅ Completed", completed_reviews)
    else:
        st.info("ℹ️ 'Status' column not found — skipping metrics.")

    # -------------------------
    # Display Table
    # -------------------------
    columns_to_display = [
        "Provider ID", "Patient ID", "POS", "CPT_HCPCS", "Diagnosis",
        "Referral", "Device", "Service_Justification",
        "T1_flagged", "T2_flagged", "Status",
        "frauds", "fraud_score", "waste_score", "abuse_score"
    ]

    available_cols = [col for col in columns_to_display if col in queue_df.columns]

    if not available_cols:
        st.warning("⚠️ No expected columns found to display.")
    else:
        st.dataframe(queue_df[available_cols])
