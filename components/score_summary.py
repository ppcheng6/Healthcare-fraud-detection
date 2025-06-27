import streamlit as st

def display_score_summary(result):
    st.subheader("🧾 Summary Risk Scores")
    def traffic_light(score):
        if score < 0.25:
            return "🟢"
        elif score < 0.5:
            return "🟡"
        else:
            return "🔴"

    st.markdown(f"""
    - **Fraud Score:** {result['fraud_score']:.2f} {traffic_light(result['fraud_score'])}
    - **Waste Score:** {result['waste_score']:.2f} {traffic_light(result['waste_score'])}
    - **Abuse Score:** {result['abuse_score']:.2f} {traffic_light(result['abuse_score'])}
    """)
