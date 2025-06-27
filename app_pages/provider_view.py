import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from datetime import datetime, timedelta
from historical_data_generator import generate_dataset

history_df = generate_dataset(num_clean=250*7, dhour=24*7, general=True)

def render(provider_id):
    
    # Aggregate history_df to provider-level summary
    provider_df = history_df.groupby("Provider ID").agg({
        "Type of service": "count",
        "Date": "max",
        "Fraud Score": "mean",
        "Waste Score": "mean",
        "Abuse Score": "mean"
     
    }).rename(columns={"Type of service": "Service Count", "Date": "Last Updated"}).reset_index()

    provider_ids = list(provider_df["Provider ID"].unique())
    
    if provider_id in provider_ids:
        default_index = provider_ids.index(provider_id)
    else:
        default_index = 0  # fallback to the first item
    
    provider_id = st.sidebar.selectbox("Select Provider", provider_ids, index=default_index)

    # Provider summary row
    summary = provider_df[provider_df["Provider ID"] == provider_id].iloc[0]

    # Claims history for selected provider
    provider_claims = history_df[history_df["Provider ID"] == provider_id].copy()
    provider_claims["Date"] = pd.to_datetime(provider_claims["Date"])

    st.title(f"📈 Provider View: {provider_id}")

    # Fraud Score Trend
    st.subheader("📉 Fraud Score Trend")
    
    fraud_trend = provider_claims.groupby("Date")["Fraud Score"].mean().reset_index()
    fraud_chart = alt.Chart(fraud_trend).mark_line(point=True).encode(
        x="Date:T",
        y=alt.Y("Fraud Score:Q", scale=alt.Scale(domain=[0, 2]))
    ).properties(height=300)
    st.altair_chart(fraud_chart, use_container_width=True)

    # Alert Volume Over Time 
    st.subheader("📊 Alert Volume Over Time")
    alert_trend = provider_claims.groupby("Date")["Alerts"].sum().reset_index()
    alert_chart = alt.Chart(alert_trend).mark_bar().encode(
        x="Date:T",
        y="Alerts:Q"
    ).properties(height=300)
    st.altair_chart(alert_chart, use_container_width=True)

    # Peer Comparison
    st.subheader("🏥 Peer Comparison")
    peer_data = provider_df[["Provider ID", "Fraud Score"]].copy()
    peer_data["Color"] = peer_data["Provider ID"].apply(
        lambda pid: "Current" if pid == provider_id else "Peer"
    )
    bar_chart = alt.Chart(peer_data).mark_bar().encode(
        x="Provider ID",
        y="Fraud Score",
        color=alt.Color("Color", scale=alt.Scale(domain=["Current", "Peer"], range=["orange", "steelblue"]))
    ).properties(height=300)
    st.altair_chart(bar_chart, use_container_width=True)

    # Service Metrics
    st.subheader("📦 Service Metrics")
    st.metric("Total Alerts (30d)", int(provider_claims["Alerts"].sum()))
    st.metric("Service Count", int(summary["Service Count"]))
    st.metric("Fraud Score", f"{summary['Fraud Score']:.2f}")
    st.metric("Waste Score", f"{summary['Waste Score']:.2f}")
    st.metric("Abuse Score", f"{summary['Abuse Score']:.2f}")
    st.metric("Last Updated", summary["Last Updated"])

    # Optional: Error rate simulation
    st.subheader("📍 Biometric/Geolocation Error Rate")
    err_rate = np.random.uniform(0, 0.15)
    st.progress(err_rate)
    st.write(f"Current error rate: {err_rate:.2%}")

    
if __name__ == "__main__":
    render()