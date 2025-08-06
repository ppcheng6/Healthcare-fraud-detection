import streamlit as st
import pandas as pd

# ✅ One-time reusable CSS block for consistent style


def show_detailed_result(result, dataset, history_df, T2=False, AI_display=False):
    """
    Display a detailed analysis of a provider's flagged service in the Streamlit interface.

    Depending on the arguments, it shows:
    - Same-day services by the same provider.
    - Rule-based fraud/waste/abuse alerts.
    - AI model scores and explanations (if enabled).

    Args:
        result (dict): Dictionary containing computed alerts, scores, and flags (e.g., `t1_alerts`, `AI_kickback_scheme_fraud_score`).
        dataset (dict): The current claim being reviewed (must contain keys like 'Provider ID', 'Patient ID', 'Date', 'Time').
        history_df (pd.DataFrame): Claims history used to extract same-day context.
        T2 (bool, optional): Whether this evaluation was part of Tier 2 rule evaluation. Enables extended alert display. Defaults to False.
        AI_display (bool, optional): If True, displays AI model scores and explanation. Defaults to False.

    Returns:
        None. Renders Streamlit elements directly.
    """

    
    show_details = st.toggle("📂 Show more about this provider", key="show_more_info")
    st.markdown("<hr>", unsafe_allow_html=True)    
    
    #show_details = True
    if show_details:
        
        if T2:
            # ✅ Same-day services
            same_day_services = history_df[
                (history_df['Provider ID'] == dataset['Provider ID']) &
                (history_df['Date'] == dataset['Date']) &
                ~(
                    (history_df['Patient ID'] == dataset['Patient ID']) &
                    (history_df['Time'] == dataset['Time']) &
                    (history_df['CPT_HCPCS'] == dataset['CPT_HCPCS'])
                )
            ]
    
            if not same_day_services.empty:
                st.markdown("<h3>📅 Other Services by This Provider on Same Date</h3>", unsafe_allow_html=True)
                st.table(
                    same_day_services[['Patient ID', 'Time', 'POS', 'Diagnosis', 'CPT_HCPCS']].reset_index(drop=True)
                )
    
            st.markdown("<hr>", unsafe_allow_html=True)

        # ✅ Rule-based alerts
        st.markdown("<h3>🧠 Rule-Based Explanation</h3>", unsafe_allow_html=True)

        def show_alerts(alert_list, title, icon):
            if alert_list:
                st.markdown(f"<div class='section-box'><strong>{icon} {title} ({len(alert_list)} alerts)</strong>", unsafe_allow_html=True)
                for alert in alert_list:
                    st.markdown(f"- {alert}")
                st.markdown("</div>", unsafe_allow_html=True)
        if T2:
            show_alerts(result.get("fraud_alerts", []), "Fraud Alerts", "🚨")
            show_alerts(result.get("waste_alerts", []), "Waste Alerts", "♻️")
            show_alerts(result.get("abuse_alerts", []), "Abuse Alerts", "⚠️")
        else:
            show_alerts(result.get("t1_alerts", []), "T1 Alerts", "🚨")
      

        if AI_display:
            
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown("<h3>📊 Hybrid Model Results</h3>", unsafe_allow_html=True)
            show_alerts(result.get("hybrid_kickback_alert", []), "Kickback Alert", "💸")
            show_alerts(result.get("hybrid_multiple_unnecessary_alert", []), "Multiple unnecessary Alert", "🩻")
            show_alerts(result.get("hybrid_unnecessary_lab_alert", []), "Unnecessary_Lab Alert", "🧫")
            show_alerts(result.get("hybrid_upcoding_alert", []), "Upcoding Alert", "📊")
            show_alerts(result.get("hybrid_waste_alerts", []), "Waste Alerts", "♻️")
            show_alerts(result.get("hybrid_abuse_alerts", []), "Abuse Alerts", "⚠️")
            
            st.markdown("<hr>", unsafe_allow_html=True)
            
            # ✅ AI model scores
            st.markdown("<h3>📊 AI Model Scores</h3>", unsafe_allow_html=True)
    
            ai_scores = {
                "Kickback": result.get("AI_kickback_scheme_fraud_score", 0),
                "Unnecessary Lab": result.get("AI_unnecessary_lab_fraud_score", 0),
                "Upcoding": result.get("AI_up_coding_fraud_score", 0),
                "Multiple Services": result.get("AI_multiple_unnecessary_services_fraud_score", 0),
                "Waste Detection": result.get("AI_waste_score", 0),
                "Abuse Detection": result.get("AI_abuse_score", 0)
            }
    
            col1, col2 = st.columns(2)
            with col1:
                for key in list(ai_scores.keys())[:3]:
                    st.markdown(f"<div class='section-box'><strong>{key}:</strong> {ai_scores[key]:.2f}</div>", unsafe_allow_html=True)
            with col2:
                for key in list(ai_scores.keys())[3:]:
                    st.markdown(f"<div class='section-box'><strong>{key}:</strong> {ai_scores[key]:.2f}</div>", unsafe_allow_html=True)
    
            # ✅ Collapsible SHAP / AI explanation
            with st.expander("🧠 Detailed AI Model Explanation"):
                st.write("""
                These scores are generated by AI models:
                - **Kickback:** flags repeated vendor referrals and unusual provider-patient patterns.
                - **Unnecessary Lab:** detects redundant or low-justification lab tests.
                - **Upcoding:** highlights possible billing for higher-cost procedures.
                - **Multiple Unnecessary Services:** looks for redundant or incompatible services in one visit.
                - **Waste & Abuse:** checks for frequency violations and overuse patterns.
                """)

        st.markdown("<hr>", unsafe_allow_html=True)

