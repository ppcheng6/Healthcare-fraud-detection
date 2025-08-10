import streamlit as st
import pandas as pd
from components.result_display import show_detailed_result
from backend.storage_sqlite import store_Audit

def render(dataset1: pd.DataFrame, history_df: pd.DataFrame, username: str):
    """
    Renders the dataset review interface for expert-level users.

    Allows selection by provider and record-level audit actions:
    - Confirm fraud
    - Mark valid
    - Flag for retraining
    - Escalate for legal/policy

    Args:
        dataset (pd.DataFrame): The full active dataset with fraud signals.
        history_df (pd.DataFrame): Past historical claims for context.
        username (str): Logged-in expert's username.

    Returns:
        None
    """
    st.header("🗂️ Review Dataset")


    if "Provider ID" not in dataset1.columns:
        st.warning("⚠️ Missing `Provider ID` column.")
        return
    # -- Defensive: Drop legacy QA columns if present
    dataset = dataset1.drop(columns=["Is_Correct", "CP", "Error Category", "Fraud Label"], errors="ignore")

    provider_ids = sorted(dataset["Provider ID"].unique())
    selected_provider = st.sidebar.selectbox("Provider ID", provider_ids)

    filtered_df = dataset[(dataset["Provider ID"] == selected_provider) & (dataset["Status"] != "Completed" )]

    if filtered_df.empty:
        st.warning("No active cases for this provider.")
        return

    # Drop distracting columns if present
    filtered_df = filtered_df.drop(
        columns=["Fraud Category", "pattern_scores", "t1_score", "t1_alerts"],
        errors="ignore"
    )

    # Table view
    st.dataframe(filtered_df)

    # Dataset selection
    selected_index = st.selectbox("Select Dataset", filtered_df.index.tolist())
    selected_row = filtered_df.loc[selected_index].to_dict()

    # --- Detailed Explanation ---
    show_detailed_result(
        selected_row,
        selected_row,
        history_df,
        T2=True,
        AI_display=True
    )

    if st.toggle("🧾 Show Full JSON"):
        st.json(selected_row)

    if st.button("📥 Download JSON for Forensics"):
        st.download_button(
            label="Download JSON",
            data=pd.Series(selected_row).to_json(),
            file_name=f"claim_{selected_row.get('Patient ID', 'unknown')}.json",
            mime="application/json"
        )

    # --- Expert Actions ---
    st.subheader("✅ Expert Actions")
    col1, col2, col3, col4 = st.columns(4)

    def _store_audit_and_update(action_label, decision_code, level="Expert"):
        """
        Generic audit handler and dataset status updater.

        Args:
            action_label (str): Description of action (for UI).
            decision_code (str): Stored decision code in DB.
            level (str): User level (default = Expert).
        """
        store_Audit(
            username,
            provider_id=selected_row["Provider ID"],
            dataset=selected_row,
            result_data={"decision": decision_code, "by": username, "level": level},
            action=action_label
        )
        st.success(f"Saved: {action_label}")
        # NOTE: this modifies a filtered copy — doesn't persist to session/global state
        dataset1.loc[selected_index, "Status"] = "Completed"
        st.rerun()

    if col1.button("✅ Confirm Fraud"):
        _store_audit_and_update("Confirm Fraud", "fraud_final")

    if col2.button("❌ Mark Valid"):
        _store_audit_and_update("Mark Valid", "override_valid")

    if col3.button("🔁 Flag for Retraining"):
        _store_audit_and_update("Flag for Retraining", "retrain")

    if col4.button("⚖️ Escalate for Legal/Policy"):
        _store_audit_and_update("Escalate for Legal/Policy", "legal")

    st.info("🔒 All actions are audit-logged.")
