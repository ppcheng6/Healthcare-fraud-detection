import streamlit as st
from components.data_form import data_input_form
from components.score_summary import display_score_summary
from components.result_display import show_detailed_result
from backend.evaluate import evaluate_full_pipeline
from backend.storage_sqlite import store_violation, store_feedback   # ✅ use new module
from datetime import datetime

def render(history_df):
    st.title("🚑 Real Time Fraud Detection")
    data = data_input_form()

    if data:
        provider_id = data["Provider ID"]
        
        result, history_df = evaluate_full_pipeline(history_df, data)

        # ✅ Save to SQLite instead of writing JSON or CSV
        store_violation(provider_id, data, result)

        # ✅ Keep your session state
        st.session_state.latest_result = result
        st.session_state.latest_data = data
        st.session_state.history_df = history_df
        st.session_state.provider_id = provider_id

    if "latest_result" in st.session_state:
        result = st.session_state.latest_result
        data = st.session_state.latest_data
        history_df = st.session_state.history_df

        display_score_summary(result)
        show_detailed_result(result, data, history_df)
         
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Correctly Detected"):
                store_feedback(data["Provider ID"], data, result, feedback="correct")
                st.success("Thanks for your feedback!")
        with col2:
            if st.button("❌ Wrong Alert"):
                store_feedback(data["Provider ID"], data, result, feedback="wrong_alert")
                st.warning("Marked for review.")

    return st.session_state.get("provider_id", None)
