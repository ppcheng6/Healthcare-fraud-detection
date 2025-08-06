# backend/controllers/mid/t2_analysis.py

import streamlit as st
import pandas as pd

def render(mid_df: pd.DataFrame):
    """
    Render the Streamlit dashboard for T2-flagged (Tier 2) suspicious cases.
    
    This function filters `mid_df` for entries where `T2_flagged == 1`, displays:
    - A metric count of such cases.
    - A bar chart showing distribution by Provider ID.
    - A detailed data table of the flagged entries.
    
    Args:
        mid_df (pd.DataFrame): The complete dataset after mid-level analysis.
            Must contain the column `T2_flagged` (1 for flagged), and relevant
            columns like `Provider ID`, `Patient ID`, `Diagnosis`, and alert scores.
        
    Returns:
        None. The function renders Streamlit visual elements.
    """

    st.header("🔎 Suspicious Valid Datasets (T2 Analysis)")

    t2_df = mid_df[mid_df["T2_flagged"] == 1]
    st.metric("T2 Cases", len(t2_df))

    if not t2_df.empty:
        bar_df = t2_df.groupby("Provider ID").size().reset_index(name="Cases")
        st.bar_chart(bar_df.set_index("Provider ID"))
        st.dataframe(t2_df[[
            "Provider ID", "Patient ID", "POS", "CPT_HCPCS", "Diagnosis",
            'Referral', 'Device', 'Service_Justification', "T2_flagged",
            "Status", "frauds", 'fraud_score', 'waste_score', 'abuse_score',
            'fraud_alerts', 'waste_alerts', 'abuse_alerts'
        ]])
    else:
        st.info("✅ No suspicious valid datasets.")
