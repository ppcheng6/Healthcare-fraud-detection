import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

import altair as alt
import pydeck as pdk
import streamlit.components.v1 as components

# Authentication & utilities
from backend.auth import show_user_info
from backend.storage_sqlite import store_Audit, load_Audit
from components.result_display import show_detailed_result
from app_pages.dashboard_utils import calculate_qa_cp_metrics

# Expert sections (modular controllers)
from backend.controllers.expert import (
    system_overview,
    tier_analysis,
    qa_cp_oversight,
    high_impact,
    ai_monitoring,
    clusters,
    audit_logs,
    review_dataset
)


def render(dataset: pd.DataFrame, history_df: pd.DataFrame):
    """
    Render the Higher/Admin Dashboard for full-system visibility.
    
    Admins can access tier reviews, QA, AI model monitoring, clusters, logs, and more.

    Args:
        dataset (pd.DataFrame): The full working dataset containing flags, alerts, and scores.
        history_df (pd.DataFrame): The historical claim data used for AI context and trend analysis.
    """

    st.title("🧠 Higher/Admin Dashboard — Full Oversight")
    show_user_info()
    username = st.session_state.get("username", "Unknown User")

    # === Sidebar Navigation ===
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

    #section = "Clusters & Patterns"
    # === Route to Section ===
    if section == "System Overview":
        system_overview.render(dataset)

    elif section in ["T1 Analysis", "T2 Analysis"]:
        tier_analysis.render(dataset, section)

    elif section == "QA Metrics & CP Oversight":
        qa_cp_oversight.render(dataset)

    elif section == "High-Impact Cases":
        high_impact.render(dataset)

    elif section == "AI Monitoring & Edge Cases":
        ai_monitoring.render(dataset, history_df, username)

    elif section == "Clusters & Patterns":
        clusters.render(dataset)

    elif section == "Audit Logs & Metrics":
        audit_logs.render()

    elif section == "Dataset Review":
        review_dataset.render(dataset, history_df, username)
