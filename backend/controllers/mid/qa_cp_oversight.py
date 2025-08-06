import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from app_pages.dashboard_utils import calculate_qa_cp_metrics

def render(dataset: pd.DataFrame):
    """
    Render the QA & CP Oversight panel for Mid-Level reviewers.

    Visuals include:
    - A heatmap of CP error distribution by fraud category.
    - Ranked error rates for CPs based on their fraud labeling.

    Parameters:
        dataset (pd.DataFrame): The annotated dataset including CP decisions and correctness.
    """
    st.header("✅ QA Metrics & CP Oversight")

    fraud_labels = [
        "Prescription Fraud", "Kickbacks and Referral Fraud", "RPM/Telemedicine Fraud",
        "Phantom Billing / Unperformed Services", "Upcoding / Overbilling", "DME Fraud",
        "Hospice/Home Health Fraud", "COVID-19 Fraud", "Lab Testing Fraud",
        "Identity/Patient Fraud", "Software/Claims System Fraud", "False Claims Act Violation",
        "Money Laundering / Wire Fraud", "Grant / Research Fraud", "Other"
    ]

    # Step 1: Enrich data
    dataset = calculate_qa_cp_metrics(dataset, fraud_labels)

    # Step 2: Verify required column
    if "Is_Correct" not in dataset.columns:
        st.warning("⚠️ `Is_Correct` column not found.")
        return

    # Step 3: Tag errors
    dataset["Error Category"] = dataset["Is_Correct"].apply(
        lambda x: "Incorrect Fraud Label" if x is False else "No Error"
    )
    errors_df = dataset[dataset["Error Category"] != "No Error"]

    # Step 4: Heatmap
    st.subheader("📊 CP Errors by Category (Heatmap)")
    if not errors_df.empty:
        heatmap_df = errors_df.groupby(
            ["Fraud Category", "Error Category"]
        ).size().reset_index(name="Count")

        pivot = heatmap_df.pivot(
            index="Fraud Category", 
            columns="Error Category", 
            values="Count"
        ).fillna(0)

        # Align fraud categories for display
        pivot = pivot.reindex(index=fraud_labels, fill_value=0)

        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(pivot, annot=True, fmt="g", cmap="YlOrRd", ax=ax)
        st.pyplot(fig)

        # Step 5: Error rate ranking
        st.subheader("🏅 Ranked CPs by Error Rate")
        total_reviews = dataset.groupby("Fraud Category").size().reset_index(name="Total Reviews")
        total_errors = errors_df.groupby("Fraud Category").size().reset_index(name="Total Errors")

        merged = pd.merge(total_reviews, total_errors, on="Fraud Category", how="left").fillna(0)
        merged["Error Rate (%)"] = round(
            (merged["Total Errors"] / merged["Total Reviews"]) * 100, 2
        )

        ranked = merged.sort_values(by="Error Rate (%)", ascending=False)
        st.dataframe(ranked)
    else:
        st.success("✅ No CP errors found! Great job.")
