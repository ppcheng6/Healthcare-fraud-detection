import streamlit as st
import pandas as pd
import altair as alt
from app_pages.dashboard_utils import detect_fraud_escalations, download_csv
from components.result_display import show_detailed_result
from backend.storage_sqlite import store_Audit

def render(dataset1: pd.DataFrame, history_df: pd.DataFrame, username: str):
    """
    Renders the AI Monitoring & Edge Cases expert panel.
    - Detects extreme AI fraud scores (edges/anomalies)
    - Visualizes escalation levels and distributions
    - Enables final expert validation or override
    """
    st.header("🤖 AI Monitoring & Edge Cases")

    # -- Defensive: Drop legacy QA columns if present
    dataset = dataset1.drop(columns=["Is_Correct", "CP", "Error Category"], errors="ignore")

    # -- Step 1: Sliders
    edge_threshold = st.slider("Edge Threshold", 0.5, 1.0, 0.85, 0.01)
    anomaly_threshold = st.slider("Anomaly Threshold", 0.5, 1.0, 0.7, 0.01)

    # -- Step 2: Define AI score columns
    fraud_score_cols = [
        "AI_kickback_scheme_fraud_score",
        "AI_multiple_unnecessary_services_fraud_score",
        "AI_unnecessary_lab_fraud_score",
        "AI_up_coding_fraud_score"
    ]

    if not all(col in dataset.columns for col in fraud_score_cols):
        st.error("🚫 Required AI fraud score columns missing from dataset.")
        return

    # -- Step 3: Detect edge/anomaly escalation
    edge_df = detect_fraud_escalations(dataset, fraud_score_cols, edge_threshold, anomaly_threshold)
    edge_df = edge_df[edge_df["Status"] == "Pending"]

    if edge_df.empty:
        st.info("✅ No Edge or Anomaly cases detected under current thresholds.")
        return

    # -- Step 4: Overview Summary
    st.success(f"Detected {len(edge_df)} flagged cases.")
    st.subheader("📊 Escalation Level Counts")

    level_counts = edge_df["EscalationLevel"].value_counts().reset_index()
    level_counts.columns = ["Level", "Count"]
    st.dataframe(level_counts)

    chart = (
        alt.Chart(level_counts)
        .mark_bar()
        .encode(x="Level:N", y="Count:Q", color="Level:N")
        .properties(title="Edge/Anomaly Case Counts")
    )
    st.altair_chart(chart, use_container_width=True)

    # -- Step 5: Boxplots of fraud scores
    melt_df = edge_df.melt(
        id_vars=["EscalationLevel"],
        value_vars=fraud_score_cols,
        var_name="Fraud Score",
        value_name="Score"
    )

    boxplot = alt.Chart(melt_df).mark_boxplot().encode(
        x="Fraud Score:N",
        y="Score:Q",
        color="EscalationLevel:N"
    ).properties(title="Fraud Score Distributions for Flagged Cases")
    st.altair_chart(boxplot, use_container_width=True)

    # -- Step 6: Data Table
    st.subheader("🧾 Detailed Flagged Cases")

    display_cols = [
        "EscalationLevel", "EdgeCount", "AnomalyCount", "Provider ID", "Patient ID", "POS",
        "Date", "CPT_HCPCS", "Diagnosis", "Referral", "Device", "Service_Justification",
        "TriggeredEdgeScores", "TriggeredAnomalyScores", "EscalationReason"
    ] + fraud_score_cols

    st.dataframe(edge_df[display_cols])
    download_csv(edge_df, "📥 Download Edge/Anomaly Cases", "edge_anomaly_cases.csv")

    # -- Step 7: Case Selection
    selected_index = st.selectbox("Select Dataset", edge_df.index.tolist())
    selected_row = edge_df.loc[selected_index].to_dict()

    show_detailed_result(selected_row, selected_row, history_df, T2=True, AI_display=True)

    if st.toggle("🧾 Show Full JSON"):
        st.json(selected_row)

    if st.button("📥 Download JSON for Forensics"):
        st.download_button(
            "Download JSON",
            data=pd.Series(selected_row).to_json(),
            file_name=f"claim_{selected_row.get('Patient ID', 'unknown')}.json",
            mime="application/json"
        )

    # -- Step 8: Audit Logging
    st.subheader("✅ Expert Actions")
    col1, col2 = st.columns(2)

    if col1.button("✅ Confirm Fraud (Final)"):
        store_Audit(
            username,
            provider_id=selected_row["Provider ID"],
            dataset=selected_row,
            result_data={"decision": "fraud_final", "by": username, "level": "Expert"},
            action="Confirm Fraud"
        )
        st.success("Saved: Confirmed fraud (final).")
        dataset.loc[selected_index, "Status"] = "Completed"
        st.rerun()

    if col2.button("❌ Mark Valid"):
        store_Audit(
            username,
            provider_id=selected_row["Provider ID"],
            dataset=selected_row,
            result_data={"decision": "override_valid", "by": username, "level": "Expert"},
            action="Mark Valid"
        )
        st.success("Saved: Overridden as valid.")
        dataset.loc[selected_index, "Status"] = "Completed"
        st.rerun()

    st.info("🔒 All actions are audit-logged.")
