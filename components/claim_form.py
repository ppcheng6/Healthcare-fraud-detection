# components/claim_form.py
import streamlit as st
from datetime import datetime
from data_set import *

def claim_input_form():
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M")

    #st.title("🚑 Claim Analysis")
    with st.form("case_form"):
        col1, col2 = st.columns(2)

        with col1:
            patient_id = st.selectbox("Patient ID", patient_ids, key="order_patient_id")
            provider_id = st.selectbox("Provider ID", provider_ids, key="order_provider_id")
            st.text_input("Time", value=time_str, disabled=True, key="order_time")
            st.text_input("Date", value=date_str, disabled=True, key="order_date")

            provider_index = provider_ids.index(provider_id)
            POS = POSs[provider_index]
            st.text_input("POS", value=POS, disabled=True)

        with col2:
            diagnosis = st.selectbox("Diagnosis", diagnoses, key="order_diagnosis")
            diagnosis_services = diagnosis_service_map.get(diagnosis, [])
            requested_service = st.selectbox("Requested Service", diagnosis_services, key=f"order_requested_service_{diagnosis}")

            Indicatoion = service_indicator_map[requested_service]
            st.text_input("Indication (reason for service)", Indicatoion)

            valid_vendors = list({
                vendor for item in order_data
                if item["Order"] == requested_service
                for vendor in item["Allowed Vendors"]
            })
            selected_vendor = st.selectbox("Vendor Sector", valid_vendors, key=f"order_vendor_{requested_service}")

            vendor_services = list({
                service for item in order_data
                if item["Order"] == requested_service and selected_vendor in item["Allowed Vendors"]
                for service in item["Vendor Services"]
            })
            vender_service = st.selectbox("Vendor's Service", vendor_services, key=f"order_vendor_service_{requested_service}_{selected_vendor}")

        submitted = st.form_submit_button("Analyse Now")

    if submitted:
        return {
            "Patient ID": patient_id,
            "Provider ID": provider_id,
            "Date": date_str,
            "Time": time_str,
            "POS": POS if 'POS' in locals() else "N/A",
            "Diagnosis": diagnosis,
            "Type of service": requested_service,
            "Vendor's service": vender_service,
            "Order_service": True
        }

    return None