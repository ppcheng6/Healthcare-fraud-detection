import streamlit as st
import pandas as pd
from components.result_display import show_detailed_result
from backend.storage_sqlite import store_Audit

def render(mid_df: pd.DataFrame, dataset: pd.DataFrame, history_df: pd.DataFrame, username: str):
    """
    Renders the Mid-Level 'Review Dataset' panel.

    Features:
    - Filters datasets by provider and fraud score
    - Displays detailed claim view
    - Enables decision-taking: Confirm Fraud / Mark Valid / Flag for Policy Review

    Parameters:
        mid_df (pd.DataFrame): Filtered dataset for Mid-Level review (T1/T2 flagged)
        history_df (pd.DataFrame): Historical audit/log data
        username (str): Logged-in reviewer name
    """
    st.header("📂 Review Datasets")

    # Ensure required columns exist
    required_cols = ["Provider ID", "fraud_score", "Status"]
    for col in required_cols:
        if col not in mid_df.columns:
            st.error(f"❌ Required column missing: `{col}`")
            return

    # Ensure fraud_score is numeric
    mid_df["fraud_score"] = pd.to_numeric(mid_df["fraud_score"], errors="coerce")
    
    # Sidebar filters

    fraud_thresh = st.sidebar.slider("Min Fraud Score", 0.0, 2.0, 0.5, 0.05)
    filtered_df1 = mid_df[
        (mid_df["fraud_score"] >= fraud_thresh) &
        (mid_df["Status"] != "Completed")
    ]    
    provider_ids = sorted(filtered_df1["Provider ID"].dropna().unique().tolist())
    if not provider_ids:
        st.warning("⚠️ No available providers to review.")
        return
    
    selected_provider = st.sidebar.selectbox("Provider ID", provider_ids)

    # Filter logic
    filtered_df = mid_df[
        (mid_df["Provider ID"] == selected_provider) &
        (mid_df["fraud_score"] >= fraud_thresh) &
        (mid_df["Status"] != "Completed")
    ]

    if filtered_df.empty:
        st.warning("⚠️ No cases match your filters.")
        return

    # Dataset Preview + Selection
    st.dataframe(filtered_df)
    selected_index = st.selectbox("Select Dataset to Review", filtered_df.index.tolist())
    selected_row = filtered_df.loc[selected_index].to_dict()

    # Detailed View
    show_detailed_result(selected_row, selected_row, history_df, T2=True)

    # Action Panel
    st.subheader("✅ Take Action")
    col1, col2, col3 = st.columns(3)

    def _store_and_refresh(action: str, decision: str):
        """Helper to store audit and refresh view"""
        store_Audit(
            username,
            selected_row["Provider ID"],
            selected_row,
            {"decision": decision, "by": username, "level": "Mid-Level"},
            action
        )
        st.success(f"Saved: {action}")
        
        st.rerun()

    if col1.button("✅ Confirm Fraud"):
        dataset.loc[selected_index, "Status"] = "Completed"
        _store_and_refresh("Confirm Fraud", "fraud")

    if col2.button("❌ Mark as Valid"):
        dataset.loc[selected_index, "Status"] = "Completed"
        _store_and_refresh("Mark as Valid", "valid")

    if col3.button("⚖️ Flag for Policy Review"):
        dataset.loc[selected_index, "Status"] = "Completed"
        _store_and_refresh("Flag for Policy Review", "policy_flag")

    st.info("🔒 All decisions are logged securely.")
    

