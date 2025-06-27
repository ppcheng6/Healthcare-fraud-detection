import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from datetime import datetime, timedelta
from historical_data_generator import generate_dataset

history_df = generate_dataset(num_clean=250*7, dhour=24*7, general=True)

def render():
    
    # Aggregate history_df to provider-level summary
    provider_df = history_df.groupby("Provider ID").agg({
        "Type of service": "count",
        "Date": "max",
        "Fraud Score": "mean",
        "Waste Score": "mean",
        "Abuse Score": "mean"
     
    }).rename(columns={"Type of service": "Service Count", "Date": "Last Updated"}).reset_index()
    
    st.sidebar.header("📋 Filters")
    score_cutoff = st.sidebar.slider("Minimum Fraud Score", 0.0, 1.5, 0.5, 0.05)

    filtered_df = provider_df[provider_df["Fraud Score"] >= score_cutoff]

    st.title("📊 High-Level Fraud Overview")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Heatmap: State vs. Avg Fraud Score")
        heat_df = history_df.groupby("State")["Fraud Score"].mean().reset_index()
        heat_chart = alt.Chart(heat_df).mark_bar().encode(
            x="State:N",
            y="Fraud Score:Q",
            color=alt.Color("Fraud Score:Q", scale=alt.Scale(scheme="redyellowgreen", reverse=True))
        ).properties(height=300)
        st.altair_chart(heat_chart, use_container_width=True)

    with col2:
        st.subheader("Top 10 Risky Providers")
        top10 = filtered_df.sort_values("Fraud Score", ascending=False).head(10)
        st.dataframe(top10[["Provider ID", "Fraud Score", "Waste Score", "Abuse Score"]])

    st.markdown("---")
    st.subheader("📌 Most Active Providers")
    st.bar_chart(provider_df.set_index("Provider ID")["Service Count"])

    st.markdown("---")
    st.subheader("🗂 Full Provider List (Filtered)")
    st.dataframe(filtered_df.sort_values("Fraud Score", ascending=False))

    
if __name__ == "__main__":
    render()
