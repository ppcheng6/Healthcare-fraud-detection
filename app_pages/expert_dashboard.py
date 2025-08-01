# expert_dashboard.py

import streamlit as st
import pandas as pd
import altair as alt
import pydeck as pdk
import streamlit.components.v1 as components
from backend.auth import show_user_info
from datetime import datetime
from backend.storage_sqlite import store_Audit, load_Audit
from components.result_display import show_detailed_result
import matplotlib.pyplot as plt
import seaborn as sns
from app_pages.dashboard_utils import calculate_qa_cp_metrics


from app_pages.dashboard_utils import (
    compute_trends,
    compute_drift,
    robust_average,
    filter_high_impact,
    detect_fraud_escalations,
    create_network_graph,
    download_csv
)

POS_TO_COORDS = {
    "11": {"Latitude": 40.7128, "Longitude": -74.0060},
    "21": {"Latitude": 34.0522, "Longitude": -88.2437},
    "31": {"Latitude": 32.7767, "Longitude": -96.7970},
}

def render(dataset, history_df):
    st.title("🧠 Higher/Admin Dashboard — Full Oversight")

    show_user_info()
    username = st.session_state.get("username", "Unknown User")

   # ---- LEFT NAVIGATION ----
    with st.sidebar:
        st.header("📂 Navigation")
        section = st.radio(
            "Go to Section",
            [
                "System Overview",
                "T1 Analysis",
                "T2 Analysis",
                "QA Metrics & CP Oversight",
                "High-Impact Cases",
                "Clusters & Patterns",
                "AI Monitoring & Edge Cases",
                "Audit Logs & Metrics",
                "Dataset Review"
            ]
        )

    if 'Is_Correct' in dataset.columns:
        dataset2 = dataset.drop(columns=['Is_Correct', 'CP', 'Error Category']).copy()
    else:
        dataset2 = dataset.copy()
    exp_df = dataset[
        (dataset["T1_flagged"] == 1) |
        (dataset["T2_flagged"] == 1)
    ].copy()

    exp_df = exp_df.drop(columns=['Fraud Category'])
    
    # section = "AI Monitoring & Edge Cases"
    # -------------------------------------------------------
    # RBAC: Higher/Admin sees ALL datasets
    # -------------------------------------------------------
    # section = "Dataset Review"
    if section == "System Overview":
        st.header("📊 System Fraud Overview")
        
        # === % FWA Detected ===
        if "T1_flagged" in dataset.columns or "T2_flagged" in dataset.columns:
            flagged = 0
            if "T1_flagged" in dataset.columns:
                flagged += dataset["T1_flagged"].sum()
            if "T2_flagged" in dataset.columns:
                flagged += dataset["T2_flagged"].sum()
        
            total = len(dataset)
            fwa_pct = round((flagged / total)/2 * 100, 2) if total > 0 else 0
            st.metric("% FWA Detected", f"{fwa_pct}%")
        else:
            st.metric("% FWA Detected", "N/A")
        
        # === $ Recovered ===
        if "Amount" in dataset.columns and "Decision" in dataset.columns:
            recovered_df = dataset[
                dataset["Decision"].str.lower().isin(["fraud", "fraud_final"])
            ]
            recovered_amount = recovered_df["Amount"].sum()
            st.metric("$ Recovered", f"${recovered_amount:,.2f}")
        else:
            st.metric("$ Recovered", "N/A")
        
        # === Line Chart ===
        if "Time" in dataset.columns and "fraud_score" in dataset.columns:
            trends_df = compute_trends(dataset)
            line_chart = alt.Chart(trends_df).mark_line().encode(
                x="Time:T",
                y="fraud_score:Q"
            ).properties(title="Fraud Score Trends")
            st.altair_chart(line_chart, use_container_width=True)
    
        else:
            st.info("Fraud trends data not available.")
        
        # === Leaderboard: Top 5 Providers ===
        st.subheader("🏆 Top 5 Providers (by Total Fraud Score)")
        
        if "Provider ID" in dataset.columns and "fraud_score" in dataset.columns:
            # Group by Provider ID and sum fraud_score (no filter)
            top_providers = (
                dataset.groupby("Provider ID")["fraud_score"]
                .sum()
                .sort_values(ascending=False)
                .head(5)
                .reset_index()
            )
            top_providers.columns = ["Provider ID", "Total Fraud Score"]
            st.dataframe(top_providers)
        else:
            st.info("Not enough data to generate leaderboard.")

    # ----------------------------------------
    # T1 Analysis
    # ----------------------------------------
    elif section == "T1 Analysis":

        st.header("🔍 Invalid Datasets (T1 Analysis)")
        
        t1_df = exp_df[exp_df["T1_flagged"] == 1]
        t1_df = t1_df.drop(columns=['pattern_scores'])
        st.metric("T1 Cases", len(t1_df))
        
        if not t1_df.empty:
            t1_bar_df = t1_df.groupby("Provider ID").size().reset_index(name="Cases")
            st.bar_chart(t1_bar_df.set_index("Provider ID"))
        
            st.dataframe(
                t1_df[["Dataset ID", "Provider ID", "fraud_score", "Notes"]]
                if "Notes" in t1_df.columns else t1_df
            )
        else:
            st.info("✅ No invalid datasets found.")

    # ----------------------------------------
    # T2 Analysis
    # ----------------------------------------
    elif section == "T2 Analysis":
        st.header("🔎 Suspicious Valid Datasets (T2 Analysis)")
    
        t2_df = exp_df[exp_df["T2_flagged"]==1]
        t2_df = t2_df.drop(columns=['pattern_scores'])
        st.metric("T2 Cases", len(t2_df))
    
        if not t2_df.empty:
            bar_df = t2_df.groupby("Provider ID").size().reset_index(name="Cases")
            st.bar_chart(bar_df.set_index("Provider ID"))
            st.dataframe(t2_df[["Dataset ID", "Provider ID", "fraud_score", "Notes"]] if "Notes" in t2_df.columns else t2_df)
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
            # ERule: Any record with Is_Correct == False is an error
            if "Is_Correct" not in dataset.columns:
                st.warning("⚠️ `Is_Correct` column not found; unable to calculate error categories.")
            else:
                # Calculate Error Category (simple example)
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
         
    # -------------------------------------------------------
    # High-Impact Case Parameters (INLINE, above metrics)
    # -------------------------------------------------------
    
    
    elif section == "High-Impact Cases":
        st.header("🚩 High-Impact Cases")
    
        st.subheader("⚙️ High-Impact Case Parameters")
    
        col1, col2 = st.columns(2)
    
        with col1:
            fraud_score_threshold = st.slider(
                "Minimum Overall Fraud Score",
                min_value=4.0,
                max_value=5.0,
                value=4.1,
                step=0.1
            )
        """
        with col2:
            flagged_only = st.checkbox(
                "Include Only T1/T2 Flagged Cases", value=True
            )
        """
        flagged_only = False
        # =============================
        # Filter High-Impact Cases
        # =============================
    
        high_risk_df = dataset[dataset["fraud_score"] >= fraud_score_threshold]
    
        if flagged_only:
            flagged_df = dataset[(dataset["T1_flagged"] == 1) | (dataset["T2_flagged"] == 1)]
            combined_df = pd.concat([high_risk_df, flagged_df], ignore_index=True)
        else:
            combined_df = high_risk_df.copy()
    
        # Drop duplicates using only hashable columns
        unique_cols = ["Provider ID", "Patient ID", "CPT_HCPCS"]
        unique_cols = [col for col in unique_cols if col in combined_df.columns]
    
        if unique_cols:
            high_impact_df = combined_df.drop_duplicates(subset=unique_cols)
        else:
            high_impact_df = combined_df.copy()
    
        # Sort by fraud score
        if "fraud_score" in high_impact_df.columns:
            high_impact_df = high_impact_df.sort_values(by="fraud_score", ascending=False)
    
        # =============================
        # High-Impact Groups — By Flags
        # =============================
    
        st.subheader("📌 High-Impact Cases by T1/T2 Flags")
    
        if not high_impact_df.empty:
            t1_df = high_impact_df[high_impact_df["T1_flagged"] == 1]
            t2_df = high_impact_df[high_impact_df["T2_flagged"] == 1]
            neither_df = high_impact_df[
                (high_impact_df["T1_flagged"] != 1) & (high_impact_df["T2_flagged"] != 1)
            ]
    
            flag_groups = [
                ("🔵 Tier 1 Flagged", t1_df),
                ("🟣 Tier 2 Flagged", t2_df),
                ("⚪ High Risk Only", neither_df)
            ]
    
            cols = st.columns(len(flag_groups))
            for idx, (label, subset) in enumerate(flag_groups):
                with cols[idx]:
                    st.markdown(f"### {label} ({len(subset)})")
                    for _, row in subset.iterrows():
                        provider = row.get("Provider ID", "N/A")
                        patient = row.get("Patient ID", "N/A")
                        diag = row.get("Diagnosis", "N/A")
                        svc = row.get("CPT_HCPCS", "N/A")
                        Referral = row.get("Referral", "N/A")
                        Device = row.get("Device", "N/A")
                        Service_Justification = row.get("Service_Justification", "N/A")
                        score = round(row.get("fraud_score", 0.0), 2)
                        st.info(
                            f"**Provider:** {provider}\n\n"
                            f"**Patient:** {patient}\n\n"
                            f"**Diagnosis:** {diag}\n\n"
                            f"**Service:** {svc}\n\n"
                            f"**Referral:** {Referral}\n\n"
                            f"**Device:** {Device}\n\n"
                            f"**Service_Justification:** {Service_Justification}\n\n"
                            f"**Fraud Score:** {score}\n\n"
                        )
    
        else:
            st.info("✅ No high-impact cases match the selected criteria.")
    
        # =============================
        # Table View — Key Columns
        # =============================
    
        st.subheader("📊 High-Impact Cases Table")
    
        columns_to_show = [
            "Provider ID", "Patient ID", "Diagnosis", "CPT_HCPCS",
            "Referral", "Device", "Service_Justification",
            "fraud_score", "T1_flagged", "T2_flagged"
        ]
        available_columns = [col for col in columns_to_show if col in high_impact_df.columns]
    
        if not high_impact_df.empty and available_columns:
            st.dataframe(high_impact_df[available_columns])
        else:
            st.info("✅ No high-impact cases found to display.")



    # -------------------------------------------------------
    # 🤖 AI Monitoring & Edge Cases
    # -------------------------------------------------------
    
    elif section == "AI Monitoring & Edge Cases":
        st.header("🤖 AI Monitoring & Edge Cases")    
        
        fraud_score_cols = [
            "AI_kickback_scheme_fraud_score",
            "AI_multiple_unnecessary_services_fraud_score",
            "AI_unnecessary_lab_fraud_score",
            "AI_up_coding_fraud_score"
        ]
    
        edge_threshold = st.slider("Edge Threshold", 0.5, 1.0, 0.85, 0.01)
        anomaly_threshold = st.slider("Anomaly Threshold", 0.5, 1.0, 0.7, 0.01)
    
        edge_df = detect_fraud_escalations(dataset2, fraud_score_cols, edge_threshold, anomaly_threshold)
        edge_df = edge_df[edge_df["Status"] == "Pending"]
        
        if not edge_df.empty:
            st.success(f"Detected {len(edge_df)} flagged cases.")
            st.write("**Escalation Level Counts:**")
            st.dataframe(edge_df["EscalationLevel"].value_counts().reset_index().rename(
                columns={'index': 'Level', 'EscalationLevel': 'Count'}))
    
            # Defensive: make sure 'EscalationLevel' exists and is string type
            if "EscalationLevel" in edge_df.columns:
                edge_df["EscalationLevel"] = edge_df["EscalationLevel"].astype(str)
            
                # Defensive: drop rows with missing EscalationLevel if needed
                edge_df_clean = edge_df.dropna(subset=["EscalationLevel"])
            
                # Use value_counts instead of Altair's count() to avoid serialization problems
                escalation_counts = (
                    edge_df_clean["EscalationLevel"]
                    .value_counts()
                    .reset_index()
                    .rename(columns={"index": "EscalationLevel", "EscalationLevel": "Count"})
                )
            
                chart = (
                    alt.Chart(escalation_counts)
                    .mark_bar()
                    .encode(
                        x=alt.X("EscalationLevel:N", title="Escalation Level"),
                        y=alt.Y("Count:Q", title="Count"),
                        color="EscalationLevel:N"
                    )
                    .properties(title="Edge/Anomaly Case Counts")
                )
            
                st.altair_chart(chart, use_container_width=True)
            else:
                st.info("No EscalationLevel data available.")
    
    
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
    
            st.write("**Detailed Flagged Cases:**")
            st.dataframe(edge_df[[
                "EscalationLevel",
                "EdgeCount",
                "AnomalyCount",
                "Provider ID",
                "Patient ID",
                "POS",
                'Date', 
                'CPT_HCPCS',
                'Diagnosis',
                'Referral',
                'Device',
                'Service_Justification',
                "TriggeredEdgeScores",
                "TriggeredAnomalyScores",
                "EscalationReason"
            ] + fraud_score_cols])
    
            download_csv(edge_df, "📥 Download Edge/Anomaly Cases", "edge_anomaly_cases.csv")
    
    
        else:
            st.info("✅ No Edge or Anomaly cases detected under current thresholds.")    
            
        selected_index = st.selectbox("Select Dataset", edge_df.index.tolist())
        selected_row = edge_df.loc[selected_index].to_dict()
        
        show_detailed_result(selected_row, selected_row, history_df, T2 = True, AI_display = True)
    
        if st.toggle("🧾 Show Full JSON"):
            st.json(selected_row)
    
        if st.button("📥 Download JSON for Forensics"):
            st.download_button(
                "Download JSON",
                data=pd.Series(selected_row).to_json(),
                file_name=f"claim_{selected_row.get('Patient ID', 'unknown')}.json",
                mime="application/json"
            )
    
        # -------------------------------------------------------
        # Actions
        # -------------------------------------------------------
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
            
    
    # -------------------------------------------------------
    # 🔗 Clusters & Emerging Patterns
    # -------------------------------------------------------
    elif section == "Clusters & Patterns":
        st.header("🔗 Clusters & Emerging Patterns")    
        
        clusters = len(dataset2['POS'].unique())
        st.metric("% clusters", f"{clusters}")
        
        Institutions = len(dataset2['POS'].unique())
        st.metric("% Institutions", f"{Institutions}")
       
        ### Network Graph ###
        st.subheader("🌐 Network Graph — Provider Referrals")
        
        if "Provider ID" in dataset2.columns and "Referral" in dataset2.columns:
            html_path = create_network_graph(dataset2)
            if html_path:
                with open(html_path, "r", encoding="utf-8") as f:
                    components.html(f.read(), height=550, width=800)
            else:
                st.info("No referral edges for network.")
        else:
            st.info("Missing Provider ID or Referral.")
    
        ### Heatmap ###
        st.subheader("🗺️ Geographic Heatmap")
        if "POS" in dataset2.columns:
            dataset2["Latitude"] = dataset2["POS"].astype(str).map(lambda x: POS_TO_COORDS.get(x, {}).get("Latitude"))
            dataset2["Longitude"] = dataset2["POS"].astype(str).map(lambda x: POS_TO_COORDS.get(x, {}).get("Longitude"))
            pos_df = dataset2.dropna(subset=["Latitude", "Longitude"])
            if not pos_df.empty:
                layer = pdk.Layer(
                    "HeatmapLayer",
                    data=pos_df,
                    get_position="[Longitude, Latitude]",
                    radius=500
                )
                view_state = pdk.ViewState(
                    latitude=pos_df["Latitude"].mean(),
                    longitude=pos_df["Longitude"].mean(),
                    zoom=4
                )
                st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state))
        
    # -------------------------------------------------------
    # 📜 Audit Logs & Metrics
    # -------------------------------------------------------
    elif section == "Audit Logs & Metrics":
        st.header("📜 Audit Logs & Metrics")
        audit_logs = load_Audit()
        
        # Convert to DataFrame
        audit_logs_df = pd.DataFrame(audit_logs)
        
        # === KPIs ===
        avg_resolution_time = "N/A"
        Actions = len(audit_logs_df)
        
        st.metric("Avg Resolution Time", f"{avg_resolution_time}")
        st.metric("Actions", Actions)
        
        # === Table: Action | User | Dataset | Time ===
        st.subheader("📑 User Audit Log")
        
        # === Show audit logs if available ===
        if len(audit_logs_df) > 0:
            
            audit_logs_df_ = audit_logs_df[["action", "user", "provider_id", "dataset", "timestamp"]] 
            st.dataframe(audit_logs_df_)
            st.download_button(
                "📥 Download Audit Logs",
                data=audit_logs_df_.to_csv(index=False),
                file_name="audit_logs.csv",
                mime="text/csv"
            )
        else:
            st.info("No audit log data available")

    # -------------------------------------------------------
    # Review Dataset
    # -------------------------------------------------------
    elif section == "Dataset Review":
        st.header("🗂️ Review Dataset")
        provider_ids = dataset2["Provider ID"].unique().tolist()
        selected_provider = st.sidebar.selectbox("Provider ID", provider_ids)
                
        filtered_df = dataset2[(dataset2["Provider ID"] == selected_provider) & (dataset2["Status"] != "Completed" )]
    
        if filtered_df.empty:
            st.warning("No cases for this provider.")
            return
                
        filtered_df = filtered_df.drop(columns=['Fraud Category', 'pattern_scores', 't1_score', 't1_alerts'])
    
            
        st.dataframe(filtered_df)
        selected_index = st.selectbox("Select Dataset", filtered_df.index.tolist())
        selected_row = filtered_df.loc[selected_index].to_dict()
        
        show_detailed_result(selected_row, selected_row, history_df, T2 = True, AI_display = True)
    
        if st.toggle("🧾 Show Full JSON"):
            st.json(selected_row)
    
        if st.button("📥 Download JSON for Forensics"):
            st.download_button(
                "Download JSON",
                data=pd.Series(selected_row).to_json(),
                file_name=f"claim_{selected_row.get('Patient ID', 'unknown')}.json",
                mime="application/json"
            )
    
        # -------------------------------------------------------
        # Actions
        # -------------------------------------------------------
        st.subheader("✅ Expert Actions")
        col1, col2, col3, col4 = st.columns(4)
    
        if col1.button("✅ Confirm Fraud"):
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
    
        if col3.button("🔁 Flag for Retraining"):
            store_Audit(
                username,
                provider_id=selected_row["Provider ID"],
                dataset=selected_row,
                result_data={"decision": "retrain", "by": username, "level": "Expert"},
                action="Flag for Retraining"
            )
            st.info("Case flagged for model retraining.")
            dataset.loc[selected_index, "Status"] = "Completed"
            st.rerun()
    
        if col4.button("⚖️ Escalate for Legal/Policy"):
            store_Audit(
                username,
                provider_id=selected_row["Provider ID"],
                dataset=selected_row,
                result_data={"decision": "legal", "by": username, "level": "Expert"},
                action="Escalate for Legal/Policy"
            )
            st.warning("Escalated for legal/policy action.")
            dataset.loc[selected_index, "Status"] = "Completed"
            st.rerun()
    
        st.info("🔒 All actions are audit-logged.")
    
    
