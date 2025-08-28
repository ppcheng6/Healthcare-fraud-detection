import streamlit as st
import pandas as pd
from datetime import datetime

from backend.storage_sqlite import store_Audit
from components.result_display import show_detailed_result
from backend.auth import show_user_info


def render(dataset: pd.DataFrame):
    """
    Renders the CP dashboard for Tier-1 flagged invalid datasets.

    Args:
        dataset (pd.DataFrame): The full dataset with fraud detection results.
    """
    st.title("🗂️ CP Dashboard — Tier 1 Invalid Datasets")

    # -------------------------------------
    # 🔒 User Info and Session Management
    # -------------------------------------
    show_user_info()
    username = st.session_state.get("username", "Unknown User")

    # -------------------------------------
    # 🧼 Input Validation
    # -------------------------------------
    if "T1_flagged" not in dataset.columns:
        st.error("❌ The dataset must have a 'T1_flagged' column.")
        st.stop()

    # Filter only T1-flagged claims
    invalid_df = dataset[dataset["T1_flagged"] == 1].copy()

    if invalid_df.empty:
        st.info("✅ No invalid datasets found — all clear!")
        return

    # -------------------------------------
    # 🎛️ Sidebar Filters
    # -------------------------------------
    st.sidebar.header("🔍 Filters")
    
    # Ensure fraud_score is numeric
    invalid_df["fraud_score"] = pd.to_numeric(invalid_df["fraud_score"], errors="coerce")

     
    threshold = st.sidebar.slider(
        "Minimum Fraud Score",
        min_value=0.0, max_value=2.0, value=0.5, step=0.05
    )
    
    filtered_df1 = invalid_df[
        (invalid_df["fraud_score"] >= threshold) &
        (invalid_df["Status"] != "Completed")
    ]    
    provider_ids = sorted(filtered_df1["Provider ID"].dropna().unique().tolist())    
    selected_provider = st.sidebar.selectbox("Provider ID", provider_ids)


    # Apply filters
    filtered_df = invalid_df[
        (invalid_df["Provider ID"] == selected_provider) &
        (invalid_df["fraud_score"] >= threshold) &
        (invalid_df["Status"] != "Completed")
    ]

    if filtered_df.empty:
        st.warning("⚠️ No invalid datasets match your filter.")
        return

    st.markdown(f"### 📑 {len(filtered_df)} Invalid Datasets Found for Provider **{selected_provider}**")

    # -------------------------------------
    # 📋 Summary Table
    # -------------------------------------
    st.dataframe(
        filtered_df[[
            "Patient ID", "Date", "CPT_HCPCS", "Diagnosis", "Referral",
            "Device", "Service_Justification", "t1_score", "t1_alerts"
        ]].sort_values("t1_score", ascending=False)
    )

    # -------------------------------------
    # 🔍 Case Review Selection
    # -------------------------------------
    selected_index = st.selectbox(
        "🔎 Select which dataset to review",
        filtered_df.index.tolist()
    )

    selected_row = filtered_df.loc[selected_index].to_dict()

    st.markdown("### 📖 Detailed Explanation")
    show_detailed_result(selected_row, selected_row, dataset)

    # -------------------------------------
    # ✅ Take Action
    # -------------------------------------
    st.markdown("---")
    st.subheader("✅ Take Action")

    col1, col2, col3 = st.columns(3)

    if col1.button("✅ Confirm Fraud"):
        store_Audit(
            user=username,
            provider_id=selected_row["Provider ID"],
            claim_data=selected_row,
            result_data={"decision": "fraud", "by": username},
            action="Confirm Fraud"
        )
        st.success("✅ Decision saved: Marked as fraud.")
        dataset.loc[selected_index, "Status"] = "Completed"
        st.rerun()

    if col2.button("❌ Mark as Valid"):
        store_Audit(
            user=username,
            provider_id=selected_row["Provider ID"],
            claim_data=selected_row,
            result_data={"decision": "valid", "by": username},
            action="Mark as Valid"
        )
        st.success("🟢 Decision saved: Marked as valid.")
        dataset.loc[selected_index, "Status"] = "Completed"
        st.rerun()

    # -------------------------------------
    # ℹ️ Logging Info
    # -------------------------------------
    st.markdown("---")
    st.info("📝 Every decision is logged securely with timestamp and user info.")
