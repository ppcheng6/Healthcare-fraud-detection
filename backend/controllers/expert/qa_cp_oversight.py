import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from app_pages.dashboard_utils import calculate_qa_cp_metrics

def render(dataset: pd.DataFrame):
    """
    Render the QA Metrics & CP Oversight dashboard section.

    This includes:
    - Error categorization from CP review actions
    - Heatmap of error distribution across fraud types
    - Ranked table of fraud categories by CP error rate

    Parameters:
        dataset (pd.DataFrame): The claims dataset with CP-reviewed results.

    Returns:
        None. Outputs content directly to the Streamlit interface.
    """
    st.header("✅ QA Metrics & CP Oversight")

    # --------------------------------------
    # Step 1: Calculate metrics and ensure CP column
    # --------------------------------------
    fraud_labels = [
        "Prescription Fraud", "Kickbacks and Referral Fraud", "RPM/Telemedicine Fraud",
        "Phantom Billing / Unperformed Services", "Upcoding / Overbilling", "DME Fraud",
        "Hospice/Home Health Fraud", "COVID-19 Fraud", "Lab Testing Fraud",
        "Identity/Patient Fraud", "Software/Claims System Fraud", "False Claims Act Violation",
        "Money Laundering / Wire Fraud", "Grant / Research Fraud", "Other"
    ]

    dataset = calculate_qa_cp_metrics(dataset, fraud_labels)
    dataset["CP"] = 1  # Ensure column exists

    # --------------------------------------
    # Step 2: Validate required columns
    # --------------------------------------
    if "Is_Correct" not in dataset.columns:
        st.warning("⚠️ `Is_Correct` column not found; unable to calculate error categories.")
        return

    # --------------------------------------
    # Step 3: Assign error categories
    # --------------------------------------
    dataset["Error Category"] = dataset.apply(
        lambda row: "Incorrect Fraud Label" if not row["Is_Correct"] else "No Error",
        axis=1
    )
    errors_df = dataset[dataset["Error Category"] != "No Error"]

    # --------------------------------------
    # Step 4: Heatmap of CP errors by fraud category
    # --------------------------------------
    st.subheader("📊 CP Errors by Category (Heatmap)")

    if not errors_df.empty:
        # Force column types
        errors_df["Fraud Category"] = errors_df["Fraud Category"].astype(str)
        errors_df["Error Category"] = errors_df["Error Category"].astype(str)

        # Group and pivot
        heatmap_df = errors_df.groupby(["Fraud Category", "Error Category"]).size().reset_index(name="Count")

        pivot_table = heatmap_df.pivot(
            index="Fraud Category",
            columns="Error Category",
            values="Count"
        ).fillna(0)

        # Align ordering with full dataset
        fraud_categories = dataset["Fraud Category"].unique()
        error_categories = errors_df["Error Category"].unique()
        pivot_table = pivot_table.reindex(index=fraud_categories, columns=error_categories, fill_value=0)

        # Plot heatmap
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(pivot_table, annot=True, fmt="g", cmap="YlOrRd", ax=ax)
        st.pyplot(fig)

        # --------------------------------------
        # Step 5: Rankings by error rate
        # --------------------------------------
        st.subheader("🏅 Ranked CPs by Error Rate")

        total_reviews = dataset.groupby("Fraud Category").size().reset_index(name="Total Reviews")
        total_errors = errors_df.groupby("Fraud Category").size().reset_index(name="Total Errors")

        merged_df = pd.merge(total_reviews, total_errors, on="Fraud Category", how="left").fillna(0)
        merged_df["Error Rate (%)"] = round((merged_df["Total Errors"] / merged_df["Total Reviews"]) * 100, 2)
        ranked_df = merged_df.sort_values(by="Error Rate (%)", ascending=False)

        st.dataframe(ranked_df)

    else:
        st.success("✅ No CP errors found! Great job!")
