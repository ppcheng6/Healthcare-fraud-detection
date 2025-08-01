# mid_level_dashboard.py

import streamlit as st
import pandas as pd
from backend.storage_sqlite import store_Audit
from components.result_display import show_detailed_result
from backend.auth import show_user_info
from app_pages.dashboard_utils import calculate_qa_cp_metrics
import matplotlib.pyplot as plt
import seaborn as sns


def render(dataset, history_df):
    st.title("🔍 Mid-Level Dashboard")

    show_user_info()
    username = st.session_state.get("username", "Unknown User")

    # ---- LEFT NAVIGATION ----
    with st.sidebar:
        st.header("📂 Navigation")
        section = st.radio(
            "Go to Section",
            ["My Queue", "T2 Analysis", "QA Metrics & CP Oversight", "Dataset Review"]
        )

    # ----------------------------------------
    # RBAC: Mid-Level Filter
    # - Invalid: All
    # - Valid: Only T2-escalated or Suspicious Valid
    # ----------------------------------------
    if "T2_flagged" not in dataset.columns:
        st.error("❌ Missing 'T2_flagged' column.")
        st.stop()

    mid_df = dataset[
        (dataset["T1_flagged"] == 1) |
        (dataset["T2_flagged"] == 1)
    ].copy()

    if mid_df.empty:
        st.info("✅ No datasets to review.")
        return

    mid_df = mid_df.drop(columns=['Fraud Category', 'pattern_scores', 'AI_kickback_scheme_fraud_score',
    'AI_multiple_unnecessary_services_fraud_score', 'AI_unnecessary_lab_fraud_score', 'AI_up_coding_fraud_score',
    'AI_waste_score', 'AI_abuse_score', 't1_score','t1_alerts'])

    # ----------------------------------------
    # My Queue — Assigned Reviews
    # ----------------------------------------
    if section == "My Queue":
        st.header("📌 My Queue — Assigned Reviews")
    
        if "Assigned To" in mid_df.columns:
            queue_df = mid_df[mid_df["Assigned To"] == username]
        else:
            queue_df = mid_df
    
        
        pending_reviews = queue_df[queue_df["Status"] == "Pending"].shape[0]
        completed_reviews = queue_df[queue_df["Status"] == "Completed"].shape[0]
        
        st.metric("Pending Reviews", pending_reviews)
        st.metric("Completed", completed_reviews)
        
    
        st.dataframe(queue_df[["Provider ID", "Patient ID", "POS", "CPT_HCPCS", "Diagnosis",
                               'Referral', 'Device', 'Service_Justification', "T1_flagged","T2_flagged", 
                               "Status", "frauds", 'fraud_score','waste_score', 'abuse_score']] if "Status" in queue_df.columns else queue_df)

    # ----------------------------------------
    # T2 Analysis
    # ----------------------------------------
    elif section == "T2 Analysis":
        st.header("🔎 Suspicious Valid Datasets (T2 Analysis)")
    
        t2_df = mid_df[mid_df["T2_flagged"]==1]
        st.metric("T2 Cases", len(t2_df))
    
        if not t2_df.empty:
            bar_df = t2_df.groupby("Provider ID").size().reset_index(name="Cases")
            st.bar_chart(bar_df.set_index("Provider ID"))
            st.dataframe(t2_df[["Provider ID", "Patient ID", "POS", "CPT_HCPCS", "Diagnosis",
                                   'Referral', 'Device', 'Service_Justification',"T2_flagged", 
                                   "Status", "frauds", 'fraud_score','waste_score', 'abuse_score',
                                   'fraud_alerts', 'waste_alerts', 'abuse_alerts']] )
        else:
            st.info("✅ No suspicious valid datasets.")
    
    # ----------------------------------------
    # QA Metrics & CP Oversight (calculated)
    # ----------------------------------------
    elif section == "QA Metrics & CP Oversight":
        st.header("✅ QA Metrics & CP Oversight")
        
        # === CP Accuracy ===
        fraud_labels = ["Prescription Fraud", "Kickbacks and Referral Fraud", "RPM/Telemedicine Fraud",
                       "Phantom Billing / Unperformed Services", "Upcoding / Overbilling", "DME Fraud",
                       "Hospice/Home Health Fraud", "COVID-19 Fraud", "Lab Testing Fraud",
                       "Identity/Patient Fraud", "Software/Claims System Fraud", "False Claims Act Violation",
                       "Money Laundering / Wire Fraud", "Grant / Research Fraud", "Other"
                      ]
        dataset = calculate_qa_cp_metrics(dataset, fraud_labels)
        
        # --- Defensive check ---
        dataset["CP"] = 1
        if "CP" in dataset.columns:
            # rule: Any record with Is_Correct == False is an error
            if "Is_Correct" not in dataset.columns:
                st.warning("⚠️ `Is_Correct` column not found; unable to calculate error categories.")
            else:
                # Calculate Error Category 
                dataset["Error Category"] = dataset.apply(
                    lambda row: "Incorrect Fraud Label" if not row["Is_Correct"] else "No Error",
                    axis=1
                )
        
                # Filter out 'No Error'
                errors_df = dataset[dataset["Error Category"] != "No Error"]
        
                # --- Heatmap: CP vs Error Category ---
                st.subheader("📊 CP Errors by Category (Heatmap)")
        
                if not errors_df.empty:
                    errors_df["Fraud Category"] = errors_df["Fraud Category"].astype(str)
                    errors_df["Error Category"] = errors_df["Error Category"].astype(str)
            
                    heatmap_df = errors_df.groupby(
                        ["Fraud Category", "Error Category"]
                    ).size().reset_index(name="Count")
            
                    heatmap_pivot = heatmap_df.pivot(
                        index="Fraud Category",
                        columns="Error Category",
                        values="Count"
                    ).fillna(0)
            
                    fraud_categories = dataset["Fraud Category"].unique()
                    error_categories = errors_df["Error Category"].unique()
            
                    heatmap_pivot = heatmap_pivot.reindex(
                        index=fraud_categories,
                        columns=error_categories,
                        fill_value=0
                    )
            
                    fig, ax = plt.subplots(figsize=(12, 6))
                    sns.heatmap(heatmap_pivot, annot=True, fmt="g", cmap="YlOrRd", ax=ax)
                    st.pyplot(fig)
        
                    # --- Ranked CPs by Error Rate ---
                    st.subheader("🏅 Ranked CPs by Error Rate")
        
                    total_reviews_per_cp = dataset.groupby("Fraud Category").size().reset_index(name="Total Reviews")
                    total_errors_per_cp = errors_df.groupby("Fraud Category").size().reset_index(name="Total Errors")
        
                    error_rate_df = pd.merge(total_reviews_per_cp, total_errors_per_cp, on="Fraud Category", how="left").fillna(0)
                    error_rate_df["Error Rate (%)"] = round(
                        (error_rate_df["Total Errors"] / error_rate_df["Total Reviews"]) * 100, 2
                    )
                    error_rate_df = error_rate_df.sort_values(by="Error Rate (%)", ascending=False)
        
                    st.dataframe(error_rate_df)
                else:
                    st.success("✅ No CP errors found! Great job!")
        else:
            st.info("ℹ️ `CP` column not found; cannot calculate QA metrics.")

    elif section == "Dataset Review":
        # ----------------------------------------
        # Dataset Review
        # ----------------------------------------
        st.header("📂 Review Datasets")
    
        provider_ids = mid_df["Provider ID"].unique().tolist()
        selected_provider = st.sidebar.selectbox("Provider ID", provider_ids)
    
        fraud_thresh = st.sidebar.slider("Min Fraud Score", 0.0, 2.0, 0.5, 0.05)
    
        filtered_df = mid_df[
            (mid_df["Provider ID"] == selected_provider) &
            (mid_df["fraud_score"] >= fraud_thresh) & (mid_df["Status"] != "Completed" )
        ]
    
        if filtered_df.empty:
            st.warning("⚠️ No cases match your filters.")
            return
    
        st.dataframe(filtered_df)
    
        selected_index = st.selectbox("Select Dataset to Review", filtered_df.index.tolist())
        selected_row = filtered_df.loc[selected_index].to_dict()
    
        show_detailed_result(selected_row, selected_row, history_df, T2 = True)
    
        # ----------------------------------------
        # Actions
        # ----------------------------------------
        st.subheader("✅ Take Action")
        col1, col2, col3 = st.columns(3)
    
        if col1.button("✅ Confirm Fraud"):
            store_Audit(
                username,
                provider_id=selected_row["Provider ID"],
                dataset=selected_row,
                result_data={"decision": "fraud", "by": username, "level": "Mid-Level"},
                action="Confirm Fraud"
            )
            dataset.loc[selected_index, "Status"] = "Completed"
            st.success("Saved: Confirmed fraud.")
            st.rerun()
    
        if col2.button("❌ Mark as Valid"):
            store_Audit(
                username,
                provider_id=selected_row["Provider ID"],
                dataset=selected_row,
                result_data={"decision": "valid", "by": username, "level": "Mid-Level"},
                action="Mark as Valid"
            )
            dataset.loc[selected_index, "Status"] = "Completed"
            st.success("Saved: Marked as valid.")
            st.rerun()
    
        if col3.button("⚖️ Flag for Policy Review"):
            store_Audit(
                username,
                provider_id=selected_row["Provider ID"],
                dataset=selected_row,
                result_data={"decision": "policy_flag", "by": username, "level": "Mid-Level"},
                action="Flag for Policy Review"
            )
            dataset.loc[selected_index, "Status"] = "Completed"
            st.info("Flagged for policy review.")
            st.rerun()
    
        st.info("🔒 All decisions are logged securely.")
