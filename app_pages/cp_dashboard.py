# cp_dashboard.py

import streamlit as st
import pandas as pd
from datetime import datetime
from backend.storage_sqlite import store_Audit
from components.result_display import show_detailed_result
from backend.auth import show_user_info


def render(dataset):
    st.title("🗂️ CP Dashboard — Tier 1 Invalid Datasets")

    # -------------------------------------------------------
    # Show logged in user & role info
    # -------------------------------------------------------
    show_user_info()
    username = st.session_state.get("username", "Unknown User")

    # -------------------------------------------------------
    # Filter for Invalid Only (assumes 'Fraud Label' column)
    # -------------------------------------------------------
    if "T1_flagged" not in dataset.columns:
        st.error("❌ The dataset must have a 'T1_flagged' column.")
        st.stop()

    invalid_df = dataset[dataset["T1_flagged"] == 1].copy()
    if invalid_df.empty:
        st.info("✅ No invalid datasets found — all clear!")
        return

    # -------------------------------------------------------
    # Sidebar Filters: Provider + Fraud Score Threshold
    # -------------------------------------------------------
    st.sidebar.header("🔍 Filters")

    provider_ids = invalid_df["Provider ID"].unique().tolist()
    selected_provider = st.sidebar.selectbox("Provider ID", provider_ids)

    threshold = st.sidebar.slider(
        "Minimum Fraud Score",
        min_value=0.0, max_value=2.0, value=0.5, step=0.05
    )

    # -------------------------------------------------------
    # Apply Filters
    # -------------------------------------------------------
    filtered_df = invalid_df[
        (invalid_df["Provider ID"] == selected_provider) &
        (invalid_df["fraud_score"] >= threshold) & (invalid_df["Status"] != "Completed" )
    ]

    if filtered_df.empty:
        st.warning("⚠️ No invalid datasets match your filter.")
        return

    st.markdown(f"### 📑 {len(filtered_df)} Invalid Datasets Found for Provider **{selected_provider}**")

    # -------------------------------------------------------
    # Show Table
    # -------------------------------------------------------
    st.dataframe(
        filtered_df[[
            "Patient ID",
            "Date",
            "CPT_HCPCS",
            "Diagnosis",
            "Referral",
            "Device",
            "Service_Justification",
            "t1_score",
            "t1_alerts", 
        ]].sort_values("t1_score", ascending=False)
    )

    # -------------------------------------------------------
    # Select a Dataset to Review
    # -------------------------------------------------------
    selected_index = st.selectbox(
        "🔎 Select which dataset to review",
        filtered_df.index.tolist()
    )

    selected_row = filtered_df.loc[selected_index].to_dict()

    st.markdown("### 📖 Detailed Explanation")
    show_detailed_result(selected_row, selected_row, dataset)

    # -------------------------------------------------------
    # Actions
    # -------------------------------------------------------
    st.markdown("---")
    st.subheader("✅ Take Action")
    
    col1, col2, col3 = st.columns(3)

    if col1.button("✅ Confirm Fraud"):
        
        store_Audit(
            username,
            provider_id=selected_row["Provider ID"],
            dataset=selected_row,
            result_data={"decision": "fraud", "by": username},
            action="Confirm Fraud"
        )
        st.success("Decision saved: Marked as fraud.")
        dataset.loc[selected_index, "Status"] = "Completed"
        st.rerun()

    if col2.button("❌ Mark as Valid"):
        store_Audit(
            user = username,
            provider_id=selected_row["Provider ID"],
            claim_data=selected_row,
            result_data={"decision": "valid", "by": username},
            action="Mark as Valid"
        )
        st.success("Decision saved: Marked as valid.")
        dataset.loc[selected_index, "Status"] = "Completed"
        st.rerun()

    st.markdown("---")
    st.info("📝 Every decision is logged securely with timestamp and user info.")
