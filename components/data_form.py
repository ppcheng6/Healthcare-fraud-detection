# components/claim_form.py
import streamlit as st
from datetime import datetime
from data_set import *
import random


def data_input_form():
    now = datetime.now()
    
    
    case_type = st.selectbox("See also other services...", [
            "Order service",
            "General service"
        ])
        

    # 🗂️ Data Analysis Form
    with st.form("case_form"):
        st.markdown("### 🗂️ **Data Information**", unsafe_allow_html=True)

        if case_type == "General service":
            
            with st.container():
                col1, col2 = st.columns(2)
                with col1:
                    default_patient = random.choice(patient_ids)
                    patient_id = st.selectbox("👤 Patient ID", patient_ids, index=patient_ids.index(default_patient))
                    
                    default_provider = random.choice(provider_ids)
                    provider_id = st.selectbox("👨‍⚕️ Provider ID", provider_ids, index=provider_ids.index(default_provider))
                    time_input = st.time_input("⏰ Time", value=now.time())
                    date_input = st.date_input("📅 Date", value=now.date())
                    
                with col2:
       
                    provider_index = provider_ids.index(provider_id)
                    POS = st.selectbox("🏥 POS", POSs, index=provider_index)
                    diagnosis = st.selectbox("🩺 Diagnosis", diagnoses, key="order_diagnosis")
                                       
                    diagnosis_services = diagnosis_service_map.get(diagnosis, [])
                    service = st.selectbox(
                        "💡 Service",
                        services                       
                    )
            
            
        elif case_type == "Order service":    
            col1, col2 = st.columns(2)
            with col1:
                patient_id = st.selectbox("👤 Patient ID", patient_ids, key="order_patient_id")
                provider_id = st.selectbox("👨‍⚕️ Provider ID", provider_ids, index=4,  key="order_provider_id")
                time_input = st.time_input("⏰ Time", value=now.time())
                date_input = st.date_input("📅 Date", value=now.date())
                provider_index = provider_ids.index(provider_id)
                POS = st.selectbox("🏥 POS", POSs, index=provider_index)
    
            with col2:
                diagnosis = st.selectbox("🩺 Diagnosis", diagnoses, key="order_diagnosis")
                diagnosis_services = diagnosis_service_map.get(diagnosis, [])
                requested_service = st.selectbox(
                    "💡 Service Requested by Provider",
                    diagnosis_services,
                    key=f"order_requested_service_{diagnosis}"
                )
    
                Indication = service_indicator_map.get(requested_service, "N/A")
                st.text_input("📝 Reason for Request (Indication)", Indication, disabled=True)
    
                valid_vendors = list({
                    vendor for item in order_data
                    if item["Order"] == requested_service
                    for vendor in item["Allowed Vendors"]
                })
                selected_vendor = st.selectbox(
                    "🏭 Vendor Sector",
                    valid_vendors,
                    key=f"order_vendor_{requested_service}"
                )
    
                vendor_services = list({
                    service for item in order_data
                    if item["Order"] == requested_service and selected_vendor in item["Allowed Vendors"]
                    for service in item["Vendor Services"]
                })
                vender_service = st.selectbox(
                    "🔍 Vendor's Service",
                    vendor_services,
                    key=f"order_vendor_service_{requested_service}_{selected_vendor}"
                )

        # ✅ Add space & subtle separator before the button
        # st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("---")
        # st.markdown("<br>", unsafe_allow_html=True)

        # ✅ Add custom CSS for sophisticated button styling
        custom_button_css = """
            <style>
            div.stButton > button {
                background-color: #2a9d8f;
                color: white;
                padding: 0.75em 2em;
                font-size: 1.3em;
                border-radius: 8px;
                border: none;
                cursor: pointer;
            }
            div.stButton > button:hover {
                background-color: #21867a;
                transition: 0.3s;
            }
            </style>
        """
        st.markdown(custom_button_css, unsafe_allow_html=True)

        # ✅ Center the button using columns
        cols = st.columns(3)
        with cols[1]:
            submitted = st.form_submit_button("🚑 Analyse Now")

    if submitted:

        if case_type == "General service":
            
            return {
                "Patient ID": patient_id,
                "Provider ID": provider_id,
                "Date": str(date_input),
                "Time": time_input.strftime("%H:%M"),
                "POS": POS,
                "Diagnosis": diagnosis,
                "Vendor's service": "",
                "Type of service": service,
                "Order_service":False
            }
        elif case_type == "Order service":
            
            if not selected_vendor:
                st.error("Please select a vendor.")
                return None
            
            return {
                "Patient ID": patient_id,
                "Provider ID": provider_id,
                "Vendor": selected_vendor,
                "Date": str(date_input),
                "Time": time_input.strftime("%H:%M"),
                "POS": POS,
                "Diagnosis": diagnosis,
                "Type of service": requested_service,
                "Vendor's service": vender_service,
                "Order_service": True
            }

    return None
