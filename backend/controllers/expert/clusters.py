import streamlit as st
import pandas as pd
import pydeck as pdk
import streamlit.components.v1 as components
from app_pages.dashboard_utils import create_network_graph

# Static POS → Geo coordinates (expandable)
POS_TO_COORDS = {
    "11": {"Latitude": 40.7128, "Longitude": -74.0060},  # NYC
    "21": {"Latitude": 34.0522, "Longitude": -118.2437},  # LA
    "31": {"Latitude": 32.7767, "Longitude": -96.7970},   # Dallas
}

def render(dataset: pd.DataFrame):
    """
    Renders the Clusters & Emerging Patterns section.
    - Shows unique POS clusters
    - Renders referral network graph
    - Generates heatmap using static POS-to-location mapping
    """
    st.header("🔗 Clusters & Emerging Patterns")
    

    df = dataset.copy()

    # ----------------------------
    # Cluster Metrics
    # ----------------------------
    if "POS" in df.columns:
        cluster_count = df["POS"].nunique()
        st.metric("🧬 Unique Clusters", cluster_count)
        st.metric("🏥 Institutions", cluster_count)  # Same as clusters here
    else:
        st.warning("⚠️ POS column not found; cannot compute cluster count.")
        return

    # ----------------------------
    # Referral Network Graph
    # ----------------------------
    st.subheader("🌐 Network Graph — Provider Referrals")
    if {"Provider ID", "Referral"}.issubset(df.columns):
        html_path = create_network_graph(df)
        if html_path:
            try:
                with open(html_path, "r", encoding="utf-8") as f:
                    components.html(f.read(), height=550, width=800)
            except Exception as e:
                st.error(f"⚠️ Error rendering network graph: {e}")
        else:
            st.info("No referral edges found to display.")
    else:
        st.info("Missing required columns for network graph (needs Provider ID + Referral).")

    # ----------------------------
    # Geographic Heatmap
    # ----------------------------
    st.subheader("🗺️ Geographic Heatmap")

    # Map POS → coordinates
    df["Latitude"] = df["POS"].astype(str).map(lambda x: POS_TO_COORDS.get(x, {}).get("Latitude"))
    df["Longitude"] = df["POS"].astype(str).map(lambda x: POS_TO_COORDS.get(x, {}).get("Longitude"))

    geo_df = df.dropna(subset=["Latitude", "Longitude"])

    if not geo_df.empty:
        layer = pdk.Layer(
            "HeatmapLayer",
            data=geo_df,
            get_position="[Longitude, Latitude]",
            radius=500,
        )

        view_state = pdk.ViewState(
            latitude=geo_df["Latitude"].mean(),
            longitude=geo_df["Longitude"].mean(),
            zoom=4,
        )

        st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state))
    else:
        st.info("No mappable geographic coordinates found.")
