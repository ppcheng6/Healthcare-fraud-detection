import streamlit as st
from components.claim_form import claim_input_form
from components.score_summary import display_score_summary
from components.result_display import show_detailed_result
from backend.evaluate import evaluate_full_pipeline
from backend.storage import store_feedback
from datetime import datetime, timedelta
from pathlib import Path
import json
import pandas as pd

output_dir = "fraud_detection_result"

def render():
    st.title("🚑 Claim Analysis")
    claim = claim_input_form()

    if claim:
        provider_id = claim["Provider ID"]
        
        result, history_df = evaluate_full_pipeline(claim)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = Path(output_dir) / f"violations_log_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)
        
        csv_path = Path(output_dir) / "violations_logs.csv"
        pd.DataFrame([result]).to_csv(csv_path, mode='a', index=False, header=not csv_path.exists())
        
        st.session_state.latest_result = result
        st.session_state.latest_claim = claim
        st.session_state.history_df = history_df
        st.session_state.provider_id = provider_id

    if "latest_result" in st.session_state:
        result = st.session_state.latest_result
        claim = st.session_state.latest_claim
        history_df = st.session_state.history_df

        display_score_summary(result)
        show_detailed_result(result, claim, history_df)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Correctly Detected"):
                store_feedback(claim, result, feedback="correct")
                st.success("Thanks for your feedback!")
        with col2:
            if st.button("❌ Wrong Alert"):
                store_feedback(claim, result, feedback="wrong_alert")
                st.warning("Marked for review.")
    # return provider_id only if it exists
    return st.session_state.get("provider_id", None)
