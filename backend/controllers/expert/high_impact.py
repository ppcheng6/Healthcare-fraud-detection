import streamlit as st
import pandas as pd

def render(dataset1: pd.DataFrame):
    """
    Render the 'High-Impact Cases' dashboard section.
    
    This function filters and displays cases that exceed a specified fraud score threshold.
    It organizes the results by escalation flags (Tier 1, Tier 2) and provides both card-style
    and tabular representations.

    Parameters:
        dataset (pd.DataFrame): Full dataset containing all fraud detection results.

    Returns:
        None. Outputs content directly to Streamlit.
    """
    st.header("🚩 High-Impact Cases")

    # -------------------------------
    # User Controls
    # -------------------------------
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

    # Optional toggle (currently unused)
    flagged_only = False  # Add st.checkbox if desired

    # -------------------------------
    # High-Risk Filtering
    # -------------------------------
    # -- Defensive: Drop legacy QA columns if present
    dataset = dataset1.drop(columns=["Is_Correct", "CP", "Error Category"], errors="ignore")
    
    # Ensure fraud_score is numeric
    dataset["fraud_score"] = pd.to_numeric(dataset["fraud_score"], errors="coerce")
    
    high_risk_df = dataset[dataset["fraud_score"] >= fraud_score_threshold]

    if flagged_only:
        flagged_df = dataset[(dataset.get("T1_flagged") == 1) | (dataset.get("T2_flagged") == 1)]
        combined_df = pd.concat([high_risk_df, flagged_df], ignore_index=True)
    else:
        combined_df = high_risk_df.copy()

    dedup_cols = [col for col in ["Provider ID", "Patient ID", "CPT_HCPCS"] if col in combined_df.columns]
    high_impact_df = combined_df.drop_duplicates(subset=dedup_cols) if dedup_cols else combined_df.copy()

    if "fraud_score" in high_impact_df.columns:
        high_impact_df = high_impact_df.sort_values("fraud_score", ascending=False)

    # -------------------------------
    # Display by Escalation Group
    # -------------------------------
    st.subheader("📌 High-Impact Cases by T1/T2 Flags")

    if high_impact_df.empty:
        st.info("✅ No high-impact cases match the selected criteria.")
    else:
        t1_df = high_impact_df[high_impact_df.get("T1_flagged") == 1]
        t2_df = high_impact_df[high_impact_df.get("T2_flagged") == 1]
        neither_df = high_impact_df[
            (high_impact_df.get("T1_flagged") != 1) & (high_impact_df.get("T2_flagged") != 1)
        ]

        flag_groups = [
            ("🔵 Tier 1 Flagged", t1_df),
            ("🟣 Tier 2 Flagged", t2_df),
            ("⚪ High Risk Only", neither_df)
        ]

        cols = st.columns(len(flag_groups))
        for i, (label, group_df) in enumerate(flag_groups):
            with cols[i]:
                st.markdown(f"### {label} ({len(group_df)})")
                for _, row in group_df.iterrows():
                    st.info(
                        f"**Provider:** {row.get('Provider ID', 'N/A')}\n\n"
                        f"**Patient:** {row.get('Patient ID', 'N/A')}\n\n"
                        f"**Diagnosis:** {row.get('Diagnosis', 'N/A')}\n\n"
                        f"**Service:** {row.get('CPT_HCPCS', 'N/A')}\n\n"
                        f"**Referral:** {row.get('Referral', 'N/A')}\n\n"
                        f"**Device:** {row.get('Device', 'N/A')}\n\n"
                        f"**Service Justification:** {row.get('Service_Justification', 'N/A')}\n\n"
                        f"**Fraud Score:** {round(row.get('fraud_score', 0.0), 2)}"
                    )

    # -------------------------------
    # Summary Table View
    # -------------------------------
    st.subheader("📊 High-Impact Cases Table")

    display_columns = [
        "Provider ID", "Patient ID", "Diagnosis", "CPT_HCPCS",
        "Referral", "Device", "Service_Justification",
        "fraud_score", "T1_flagged", "T2_flagged"
    ]
    existing_cols = [col for col in display_columns if col in high_impact_df.columns]

    if not high_impact_df.empty and existing_cols:
        st.dataframe(high_impact_df[existing_cols])
    else:
        st.info("✅ No high-impact cases found to display.")
