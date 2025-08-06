import streamlit as st
import altair as alt
from app_pages.dashboard_utils import compute_trends

def render(dataset):
    """
    Render the system-level fraud detection overview dashboard.

    Displays:
    - % FWA detected (based on T1/T2 flags)
    - $ recovered from fraud-confirmed claims
    - Trend line of average fraud scores over time

    Args:
        dataset (pd.DataFrame): The main dataset containing fraud metadata and scores.

    Returns:
        None
    """
    st.header("📊 System Fraud Overview")

    # -------------------------------
    # % FWA Detected
    # -------------------------------
    flag_cols = [col for col in ["T1_flagged", "T2_flagged"] if col in dataset.columns]

    if flag_cols:
        flagged = sum(dataset[col].fillna(0).astype(int).sum() for col in flag_cols)
        fwa_pct = round((flagged / len(dataset)) * 100, 2)/2 if len(dataset) else 0
        st.metric("% FWA Detected", f"{fwa_pct}%")
    else:
        st.metric("% FWA Detected", "N/A")

    # -------------------------------
    # $ Recovered (based on Decision)
    # -------------------------------
    if "Amount" in dataset.columns and "Decision" in dataset.columns:
        recovered = dataset[
            dataset["Decision"].astype(str).str.lower().isin(["fraud", "fraud_final"])
        ]["Amount"].sum()
        st.metric("$ Recovered", f"${recovered:,.2f}")
    else:
        st.metric("$ Recovered", "N/A")

    # -------------------------------
    # Line Chart: Fraud Score Trends
    # -------------------------------
    if "Time" in dataset.columns and "fraud_score" in dataset.columns:
        trends_df = compute_trends(dataset)
        line_chart = alt.Chart(trends_df).mark_line().encode(
            x=alt.X("Time:T", title="Date"),
            y=alt.Y("fraud_score:Q", title="Avg Fraud Score")
        ).properties(title="📈 Fraud Score Trends Over Time")
        st.altair_chart(line_chart, use_container_width=True)
    else:
        st.info("⚠️ Not enough data to display fraud score trends.")
