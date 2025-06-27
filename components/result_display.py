import streamlit as st
import pandas as pd

def show_detailed_result(result, claim, history_df):
    show_details = st.toggle("📂 More Info", key="show_more_info")
    if show_details:
        
        # Filter: same provider, same date, excluding the current claim
        same_day_services = history_df[
            (history_df['Provider ID'] == claim['Provider ID']) &
            (history_df['Date'] == claim['Date']) &
            ~(
                (history_df['Patient ID'] == claim['Patient ID']) &
                (history_df['Time'] == claim['Time']) &
                (history_df['Type of service'] == claim['Type of service'])
            )
        ]

        if not same_day_services.empty:
            
            st.subheader("📅 Other Services by This Provider on Same Date")
            st.table(
                same_day_services[[
                    'Patient ID', 'Time', 'POS', 'Diagnosis', 'Type of service'
                ]].reset_index(drop=True)
            )

        # 🧠 Explanation (Rule-Based Alerts)
        st.subheader("🧠 Rule-Based Explanation")
                
        # Helper function for rendering alerts
        def show_alerts(alert_list, title, icon):
            if alert_list:
                with st.expander(f"{icon} {title} ({len(alert_list)} alerts)", expanded=False):
                    for alert in alert_list:
                        st.markdown(f"- {alert}")
        
        # Show categorized alert groups
        show_alerts(result.get("fraud_alerts", []), "Fraud Alerts", "🚨")
        show_alerts(result.get("waste_alerts", []), "Waste Alerts", "♻️")
        show_alerts(result.get("abuse_alerts", []), "Abuse Alerts", "⚠️")
                 
            
        st.subheader("📊 AI Model Scores")
        st.write({
            "AI_kickback": result["AI_kickback_scheme_fraud_score"],
            "AI_unnecessary_lab": result["AI_unnecessary_lab_fraud_score"],
            "AI_upcoding": result["AI_up_coding_fraud_score"],
            "AI_multiple_services": result["AI_multiple_unnecessary_services_fraud_score"],
            "AI waste detection": result['AI_waste_score'],
            "AI abuse detection": result['AI_abuse_score']
            
        })

        # Optional JSON display
        if st.toggle("🧾 Show Full JSON", key="toggle_json"):
            st.subheader("🧾 Full JSON")
            st.json(result)
