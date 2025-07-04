import streamlit as st

# ---------- Traffic light emoji helper ----------
def traffic_light(score):
    if score == 0:
        return "🟢"
    elif score < 0.5:
        return "🟡"
    else:
        return "🔴"

# ---------- Main display ----------
def display_score_summary(result):
    st.markdown("## 🧾 **Summary Risk Scores based on RBA tier 1 and 2, AI**", unsafe_allow_html=True)

    # Legend
    st.markdown("""
        <div class='legend-box'>
            <strong>Risk Level Legend:</strong> 🟢 Low &nbsp; | &nbsp; 🟡 Medium &nbsp; | &nbsp; 🔴 High
        </div>
    """, unsafe_allow_html=True)

    # Main risk scores
    col1, col2, col3 = st.columns(3)
    col1.markdown(f"""
        <div class='score-box'>
            <h2>{result['fraud_score']:.2f}</h2>
            <p>Fraud Score {traffic_light(result['fraud_score'])}</p>
        </div>
    """, unsafe_allow_html=True)

    col2.markdown(f"""
        <div class='score-box'>
            <h2>{result['waste_score']:.2f}</h2>
            <p>Waste Score {traffic_light(result['waste_score'])}</p>
        </div>
    """, unsafe_allow_html=True)

    col3.markdown(f"""
        <div class='score-box'>
            <h2>{result['abuse_score']:.2f}</h2>
            <p>Abuse Score {traffic_light(result['abuse_score'])}</p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)


