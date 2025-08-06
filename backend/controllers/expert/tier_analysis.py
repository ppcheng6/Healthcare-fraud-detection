import streamlit as st
import pandas as pd

def render(dataset1: pd.DataFrame, section: str):
    """
    Render the T1 or T2 Tier Analysis section of the expert dashboard.

    Args:
        dataset (pd.DataFrame): The complete dataset containing fraud detection metadata.
        section (str): One of ["T1 Analysis", "T2 Analysis"], used to toggle display mode.

    Returns:
        None
    """
    assert section in ["T1 Analysis", "T2 Analysis"], "Invalid section name"

    # Section-specific config
    if section == "T1 Analysis":
        st.header("🔍 Invalid Datasets (T1 Analysis)")
        flag_column = "T1_flagged"
        label = "T1 Cases"
    else:
        st.header("🔎 Suspicious Valid Datasets (T2 Analysis)")
        flag_column = "T2_flagged"
        label = "T2 Cases"

    # Defensive copy & drop unneeded columns
    # -- Defensive: Drop legacy QA columns if present
    df = dataset1.drop(columns=["Is_Correct", "CP", "Error Category"], errors="ignore")
   
    df.drop(columns=["Fraud Category", "pattern_scores"], inplace=True, errors="ignore")

    # Filter by flagged cases
    if flag_column not in df.columns:
        st.error(f"⚠️ Missing column: {flag_column}")
        return

    flagged_df = df[df[flag_column] == 1]

    st.metric(label, len(flagged_df))

    if not flagged_df.empty:
        # --------------------
        # Bar chart: Cases per Provider
        # --------------------
        grouped_df = flagged_df.groupby("Provider ID").size().reset_index(name="Cases")

        st.subheader("📊 Flagged Case Volume by Provider")
        st.bar_chart(grouped_df.set_index("Provider ID"))

        # --------------------
        # Table View
        # --------------------
        st.subheader("🧾 Detailed Cases")
        display_cols = ["Dataset ID", "Provider ID", "fraud_score", "Notes"]
        available_cols = [col for col in display_cols if col in flagged_df.columns]

        st.dataframe(flagged_df[available_cols] if available_cols else flagged_df)

    else:
        st.success("✅ No flagged cases found under this tier.")
