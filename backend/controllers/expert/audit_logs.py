import streamlit as st
import pandas as pd
from backend.storage_sqlite import load_Audit

def render():
    """
    Renders the Audit Logs & Metrics section of the Expert Dashboard.
    - Shows key metrics (e.g., number of actions)
    - Displays a table of audit logs
    - Supports CSV export
    """
    st.header("📜 Audit Logs & Metrics")

    try:
        audit_logs = load_Audit()
    except Exception as e:
        st.error(f"❌ Failed to load audit logs: {e}")
        return

    if not audit_logs:
        st.info("📭 No audit log data available.")
        return

    try:
        audit_df = pd.DataFrame(audit_logs)
    except Exception as e:
        st.error(f"❌ Error converting audit logs to DataFrame: {e}")
        return

    # -------------------------
    # KPIs
    # -------------------------
    st.subheader("📈 Key Performance Indicators")

    total_actions = len(audit_df)
    avg_resolution_time = "N/A"  # Placeholder

    st.metric("Total Actions", total_actions)
    st.metric("Avg Resolution Time", avg_resolution_time)

    # -------------------------
    # Audit Table Display
    # -------------------------
    st.subheader("📑 User Audit Log")

    preferred_cols = ["action", "user", "provider_id", "dataset", "timestamp"]
    available_cols = [col for col in preferred_cols if col in audit_df.columns]

    if available_cols:
        st.dataframe(audit_df[available_cols], use_container_width=True)

        csv_data = audit_df[available_cols].to_csv(index=False)
        st.download_button(
            "📥 Download Audit Logs",
            data=csv_data,
            file_name="audit_logs.csv",
            mime="text/csv"
        )
    else:
        st.warning("⚠️ Required audit columns are missing in the log.")
