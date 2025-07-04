import pandas as pd
import sqlite3
import streamlit as st
import hashlib
import hmac
from dotenv import load_dotenv
import os

load_dotenv(override=True) # Load .env file at runtime

def compute_sha256(file_content):
    """Compute SHA-256 hex digest."""
    sha256 = hashlib.sha256()
    sha256.update(file_content)
    return sha256.hexdigest()

def validate_file_signature(file_path, expected_signature):
    """Validate SHA-256 file signature."""
    with open(file_path, 'rb') as f:
        file_content = f.read()
    file_hash = compute_sha256(file_content)
    return hmac.compare_digest(file_hash, expected_signature)


DB_PATH = "data/data.db"

def load_table(table_name):
    """Securely load table from SQLite with signature check."""
    db_path = DB_PATH
    expected_sig = os.getenv("DB_SIG")  # store expected SHA-256 in env var

    if not validate_file_signature(db_path, expected_sig):
        raise ValueError(f"⚠️ Signature mismatch! {db_path} may have been tampered with.")

    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df

@st.cache_data(ttl=60)
def get_evidence_logs():
    return load_table("evidence_logs")

@st.cache_data(ttl=60)
def get_presence_logs():
    return load_table("presence_logs")

@st.cache_data(ttl=60)
def get_telehealth_presence_logs():
    return load_table("telehealth_presence_logs")




# ========= Provider Role Definitions =========
provider_roles = {
    "D001": "doctor",
    "D002": "radiologist",
    "D003": "nurse",
    "D004": "gastroenterologist",
    "D005": "pulmonologist",
    "D006": "pharmacist",
    "D007": "lab technician",
    "D008": "imaging technician",
    "D009": "ambulance driver",
    "D010": "home health nurse",
    "D011": "surgeon",
    "D012": "general practitioner",
    "D013": "cardiologist",
    "D014": "neurologist",
    "D015": "contractor",
}

provider_ids = list(provider_roles.keys())
second_provider_ids = ['SP001', 'SP002', 'SP003', 'SP004', 'SP005', 'SP006', 'SP007', 'SP008', 'SP009', 'SP010']
patient_ids = ['P001', 'P002', 'P003', 'P004', 'P005', 'P006', 'P007', 'P008', 'P009', 'P010', 'P011', 'P012', 'P013', 'P014', 'P015', 'P016']

# ========= Medical Necessity Mapping =========
diagnosis_service_map = {
    "J18 (Pneumonia)": ["Chest CT", "X-Ray", "Blood Panel"],
    "F03 (Dementia)": ["Cognitive Test", "Neurological Exam", "Brain scan", "Blood Panel"],
    "Z12 (Screening)": ["Colonoscopy", "Mammogram", "Blood Panel"],
    "I10 (Hypertension)": ["Blood Pressure Check", "EKG", "Basic X-Ray"],
    "E11 (Type 2 Diabetes)": ["Blood Glucose Test", "Foot Exam", "Eye Exam"],
    "N40 (Benign Prostatic Hyperplasia)": ["Prostate Exam", "Urinalysis"],
    "M54 (Back Pain)": ["Physical Therapy", "MRI", "X-Ray"],
    "R07 (Chest Pain)": ["EKG", "Chest X-Ray", "Cardiology Referral"],
    "R51 (Headache)": ["Neurological Exam", "MRI", "Blood Pressure Check"],
    "Z00 (General Medical Exam)": ["Basic Physical", "Vision Test", "Vaccination"],

    "R10 (Abdominal Pain)": ["Abdominal Ultrasound", "CT Abdomen", "Urinalysis", "Blood Panel"],
    "Z01 (Encounter for other special exam)": ["Vision Test", "Hearing Test", "Basic Physical"],
    "R53 (Malaise and fatigue)": ["CBC", "Thyroid Panel", "Physical Exam"],
    "Z09 (Follow-up exam after treatment)": ["Follow-up Visit", "Imaging Follow-up", "Lab Recheck"],
    "R63 (Symptoms related to nutrition/metabolism)": ["Nutrition Assessment", "Metabolic Panel", "Blood Glucose Test"]
}

service_indicator_map = {
    "Chest CT": "Evaluate lung infections or abnormalities",
    "X-Ray": "Visualize bones or chest for structural issues",
    "Blood Panel": "General health screening or to detect infections/inflammation",
    "Cognitive Test": "Assess memory and cognitive function",
    "Neurological Exam": "Evaluate brain and nerve function",
    "Brain scan": "Detect structural brain issues or changes",
    "Colonoscopy": "Screen for colon cancer or gastrointestinal issues",
    "Mammogram": "Detect breast abnormalities or cancer",
    "Blood Pressure Check": "Monitor cardiovascular health",
    "EKG": "Assess heart rhythm and electrical activity",
    "Basic X-Ray": "Check for skeletal or internal abnormalities",
    "Blood Glucose Test": "Monitor and diagnose blood sugar levels",
    "Foot Exam": "Detect foot issues in diabetics",
    "Eye Exam": "Screen for vision and retinal complications",
    "Prostate Exam": "Evaluate prostate health",
    "Urinalysis": "Detect urinary tract issues or kidney function",
    "Physical Therapy": "Manage pain and restore physical function",
    "MRI": "Get detailed imaging of tissues and organs",
    "Chest X-Ray": "Evaluate lungs and chest structure",
    "Cardiology Referral": "Consult specialist for heart-related concerns",
    "Basic Physical": "General wellness check",
    "Vision Test": "Assess eyesight and detect vision issues",
    "Vaccination": "Prevent infectious diseases",
    "Abdominal Ultrasound": "Visualize internal abdominal organs",
    "CT Abdomen": "Detailed imaging of abdominal structures",
    "CBC": "Check blood components for infection or anemia",
    "Thyroid Panel": "Assess thyroid function",
    "Physical Exam": "Routine health assessment",
    "Follow-up Visit": "Monitor progress after treatment",
    "Imaging Follow-up": "Track changes seen in prior imaging",
    "Lab Recheck": "Re-evaluate lab values over time",
    "Nutrition Assessment": "Evaluate dietary needs or deficiencies",
    "Metabolic Panel": "Assess metabolic function (e.g., kidney, liver)",
}


diagnoses = list(diagnosis_service_map.keys())
services = [item for sublist in diagnosis_service_map.values() for item in sublist]


# ========= Order Data List =========
order_data = [
    {
        "Order": "Chest CT",
        "Associated Diagnosis": "J18 (Pneumonia)",
        "Allowed Vendors": ["Imaging facilities1", "Imaging facilities2"],
        "Vendor Services": ["Chest CT", "CT Scan"]
    },
    {
        "Order": "X-Ray",
        "Associated Diagnosis": "M54 (Back Pain)",
        "Allowed Vendors": ["Imaging facilities1", "Imaging facilities2"],
        "Vendor Services": ["X-Ray", "Basic X-Ray"]
    },
    {
        "Order": "Blood Panel",
        "Associated Diagnosis": "Z12 (Screening)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Blood Panel", "CBC", "Metabolic Panel"]
    },
    {
        "Order": "Cognitive Test",
        "Associated Diagnosis": "F03 (Dementia)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Cognitive Test", "Memory Assessment"]
    },
    {
        "Order": "Neurological Exam",
        "Associated Diagnosis": "R51 (Headache)",
        "Allowed Vendors": ["hospital1", "hospital2"],
        "Vendor Services": ["Neurological Exam", "Cranial Nerve Test"]
    },
    {
        "Order": "Brain scan",
        "Associated Diagnosis": "F03 (Dementia)",
        "Allowed Vendors": ["Imaging facilities1", "Imaging facilities2"],
        "Vendor Services": ["Brain scan", "MRI", "CT Brain"]
    },
    {
        "Order": "Colonoscopy",
        "Associated Diagnosis": "Z12 (Screening)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Colonoscopy", "Fecal Occult Blood Test"]
    },
    {
        "Order": "Mammogram",
        "Associated Diagnosis": "Z12 (Screening)",
        "Allowed Vendors": ["Imaging facilities1", "Imaging facilities2"],
        "Vendor Services": ["Mammogram", "Breast Ultrasound"]
    },
    {
        "Order": "Blood Pressure Check",
        "Associated Diagnosis": "I10 (Hypertension)",
        "Allowed Vendors": ["DME1", "DME2"],
        "Vendor Services": ["Blood Pressure Check", "Basic EKG"]
    },
    {
        "Order": "EKG",
        "Associated Diagnosis": "R07 (Chest Pain)",
        "Allowed Vendors": ["DME1", "DME2"],
        "Vendor Services": ["EKG", "Basic EKG"]
    },
    {
        "Order": "Basic X-Ray",
        "Associated Diagnosis": "I10 (Hypertension)",
        "Allowed Vendors": ["Imaging facilities1", "Imaging facilities2"],
        "Vendor Services": ["Basic X-Ray", "X-Ray"]
    },
    {
        "Order": "Blood Glucose Test",
        "Associated Diagnosis": "E11 (Type 2 Diabetes)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Blood Glucose Test", "HbA1c", "Cholesterol Panel"]
    },
    {
        "Order": "Foot Exam",
        "Associated Diagnosis": "E11 (Type 2 Diabetes)",
        "Allowed Vendors": ["Podiatry1", "Podiatry2"],
        "Vendor Services": ["Foot Exam", "Diabetic Foot Care"]
    },
    {
        "Order": "Eye Exam",
        "Associated Diagnosis": "E11 (Type 2 Diabetes)",
        "Allowed Vendors": ["Vision1", "Vision2"],
        "Vendor Services": ["Eye Exam", "Retinal Scan"]
    },
    {
        "Order": "Prostate Exam",
        "Associated Diagnosis": "N40 (Benign Prostatic Hyperplasia)",
        "Allowed Vendors": ["hospital1", "hospital2"],
        "Vendor Services": ["Prostate Exam", "Digital Rectal Exam"]
    },
    {
        "Order": "Urinalysis",
        "Associated Diagnosis": "N40 (Benign Prostatic Hyperplasia)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Urinalysis", "Microalbumin Test"]
    },
    {
        "Order": "Physical Therapy",
        "Associated Diagnosis": "M54 (Back Pain)",
        "Allowed Vendors": ["Rehab1", "Rehab2"],
        "Vendor Services": ["Physical Therapy", "Rehabilitation"]
    },
    {
        "Order": "MRI",
        "Associated Diagnosis": "M54 (Back Pain)",
        "Allowed Vendors": ["Imaging facilities1", "Imaging facilities2"],
        "Vendor Services": ["MRI", "Repeat MRI"]
    },
    {
        "Order": "Chest X-Ray",
        "Associated Diagnosis": "R07 (Chest Pain)",
        "Allowed Vendors": ["Imaging facilities1", "Imaging facilities2"],
        "Vendor Services": ["Chest X-Ray", "X-Ray"]
    },
    {
        "Order": "Cardiology Referral",
        "Associated Diagnosis": "R07 (Chest Pain)",
        "Allowed Vendors": ["hospital1", "hospital2"],
        "Vendor Services": ["Cardiology Referral", "EKG Review"]
    },
    {
        "Order": "Basic Physical",
        "Associated Diagnosis": "Z00 (General Medical Exam)",
        "Allowed Vendors": ["hospital1", "hospital2"],
        "Vendor Services": ["Basic Physical", "Vital Signs"]
    },
    {
        "Order": "Vision Test",
        "Associated Diagnosis": "Z00 (General Medical Exam)",
        "Allowed Vendors": ["Vision2", "Vision2"],
        "Vendor Services": ["Vision Test", "Retinal Scan"]
    },
    {
        "Order": "Vaccination",
        "Associated Diagnosis": "Z00 (General Medical Exam)",
        "Allowed Vendors": ["home1", "home2"],
        "Vendor Services": ["Vaccination", "Immunization Administration"]
    }
]

order_data.extend([
    {
        "Order": "Abdominal Ultrasound",
        "Associated Diagnosis": "R10 (Abdominal Pain)",
        "Allowed Vendors": ["Imaging facilities1", "Imaging facilities2"],
        "Vendor Services": ["Abdominal Ultrasound", "Ultrasound Abdomen"]
    },
    {
        "Order": "CT Abdomen",
        "Associated Diagnosis": "R10 (Abdominal Pain)",
        "Allowed Vendors": ["Imaging facilities1", "hospital1"],
        "Vendor Services": ["CT Abdomen", "Abdomen CT"]
    },
    {
        "Order": "Urinalysis",
        "Associated Diagnosis": "R10 (Abdominal Pain)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Urinalysis", "Microalbumin Test"]
    },
    {
        "Order": "Blood Panel",
        "Associated Diagnosis": "R10 (Abdominal Pain)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Blood Panel", "CBC", "Metabolic Panel"]
    },
    {
        "Order": "Vision Test",
        "Associated Diagnosis": "Z01 (Encounter for other special exam)",
        "Allowed Vendors": ["Vision1", "Vision2"],
        "Vendor Services": ["Vision Test", "Retinal Scan"]
    },
    {
        "Order": "Hearing Test",
        "Associated Diagnosis": "Z01 (Encounter for other special exam)",
        "Allowed Vendors": ["ENT1", "ENT2"],
        "Vendor Services": ["Hearing Test", "Audiometry"]
    },
    {
        "Order": "Basic Physical",
        "Associated Diagnosis": "Z01 (Encounter for other special exam)",
        "Allowed Vendors": ["hospital1", "clinic1"],
        "Vendor Services": ["Basic Physical", "Vital Signs"]
    },
    {
        "Order": "CBC",
        "Associated Diagnosis": "R53 (Malaise and fatigue)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["CBC", "Complete Blood Count"]
    },
    {
        "Order": "Thyroid Panel",
        "Associated Diagnosis": "R53 (Malaise and fatigue)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Thyroid Panel", "TSH Test", "T3 T4"]
    },
    {
        "Order": "Physical Exam",
        "Associated Diagnosis": "R53 (Malaise and fatigue)",
        "Allowed Vendors": ["hospital1", "clinic2"],
        "Vendor Services": ["Physical Exam", "Basic Physical"]
    },
    {
        "Order": "Follow-up Visit",
        "Associated Diagnosis": "Z09 (Follow-up exam after treatment)",
        "Allowed Vendors": ["clinic1", "clinic2"],
        "Vendor Services": ["Follow-up Visit", "Office Visit"]
    },
    {
        "Order": "Imaging Follow-up",
        "Associated Diagnosis": "Z09 (Follow-up exam after treatment)",
        "Allowed Vendors": ["Imaging facilities1", "Imaging facilities2"],
        "Vendor Services": ["Imaging Follow-up", "Repeat MRI"]
    },
    {
        "Order": "Lab Recheck",
        "Associated Diagnosis": "Z09 (Follow-up exam after treatment)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Lab Recheck", "Repeat Blood Work"]
    },
    {
        "Order": "Nutrition Assessment",
        "Associated Diagnosis": "R63 (Symptoms related to nutrition/metabolism)",
        "Allowed Vendors": ["clinic1", "nutritionist1"],
        "Vendor Services": ["Nutrition Assessment", "Dietary Counseling"]
    },
    {
        "Order": "Metabolic Panel",
        "Associated Diagnosis": "R63 (Symptoms related to nutrition/metabolism)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Metabolic Panel", "Comprehensive Metabolic Panel"]
    },
    {
        "Order": "Blood Glucose Test",
        "Associated Diagnosis": "R63 (Symptoms related to nutrition/metabolism)",
        "Allowed Vendors": ["lab test1", "lab test2"],
        "Vendor Services": ["Blood Glucose Test", "HbA1c"]
    }
])


# ========= POS =========
# Facility types or places where services are claimed to have occurred

POSs = ['Clinic A', 'Clinic B', 'Hospital X', '1 Main St', 'Clinic C', 'Hospital Y', 
        '2 Elm Street', 'Wellness Center Z', '3rd Avenue Health Center', 'Downtown Medical Plaza',
        'Sunrise Clinic', 'Greenwood Hospital', 'Northside Health Hub', '456 Oak Road',
        'Community Health Center']

# ========= Datasets for Eligibility and Presence Checks =========

absent_datasets = {
    "revoked_beneficiaries": {"P001", "P012"},
    "deceased_patients": {"P015"},
    "revoked_providers": {"D013"},
    "absent_patients": {"P001", "P014"},
    "absent_providers": {"D011"}
}

# ========= CPT Cost Tiers =========

# Mapping of service cost levels to service types
cpt_value_map = {
    "Low": ["Chest CT", "X-Ray", "Blood Panel", "Cognitive Test", "Neurological Exam", "Brain scan", "Blood Panel","Colonoscopy"],
    "Medium": ["Mammogram", "Blood Panel",  "Blood Pressure Check", "EKG", "Basic X-Ray", "Blood Glucose Test", "Foot Exam", "Eye Exam", "Prostate Exam", "Urinalysis", "Physical Therapy", "MRI"],
    "High": ["Physical Therapy", "MRI", "X-Ray", "EKG", "Chest X-Ray", "Cardiology Referral", "Neurological Exam", "MRI", "Blood Pressure Check", "Basic Physical", "Vision Test", "Vaccination"]
}


# ========= Service Authorization by Role =========

# Which provider roles are allowed to perform specific services

allowed_roles = {
    "Chest CT": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "X-Ray": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Blood Panel":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"] ,
    "Cognitive Test": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Neurological Exam":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"] ,
    "Brain scan": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Blood Panel": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Colonoscopy": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Mammogram": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Blood Panel":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"] ,
    "Blood Pressure Check": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "EKG": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Basic X-Ray": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Blood Glucose Test":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"] ,
    "Foot Exam": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Eye Exam":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"] ,
    "Prostate Exam": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Urinalysis":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"] ,
    "Physical Therapy": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "MRI":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"] ,
    "EKG": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Chest X-Ray": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Cardiology Referral": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Neurological Exam": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "MRI":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"] , 
    "Blood Pressure Check":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
    "Basic Physical":["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"] ,
    "Vision Test": ["doctor", "radiologist", "nurse", "gastroenterologist",  "pharmacist", "lab technician", "imaging technician", "ambulance driver", "surgeon", "general practitioner", "cardiologist", "neurologist",  "hospital1", "hospital2"],
}

# ========= Contractors' Scope of Authorized Services =========

contractor_scope_map = {
    "D100": ["Basic X-Ray", "Ultrasound", "Urinalysis"],                        # General Lab
    "D200": ["Colonoscopy", "Blood Panel", "Fecal Occult Blood Test"],         # Diagnostic Center
    "D300": ["Basic EKG", "Blood Pressure Check", "Mobile Vital Signs"],       # Mobile Cardiac Monitoring Unit
    "D400": ["Oxygen Delivery", "Nebulizer Setup", "Portable Oxygen"],         # Durable Medical Equipment (DME)
    "D500": ["Mammogram", "Breast Ultrasound"],                                # Imaging Center – Women's Health
    "D600": ["Repeat MRI", "CT Scan", "Chest CT"],                              # Advanced Imaging Facility
    "D700": ["Home Care Visit", "Daily nurse visits", "Wound Care"],           # Home Health Agency
    "D800": ["Blood Glucose Test", "HbA1c", "Cholesterol Panel"],              # Point-of-Care Lab Testing
    "D900": ["Physical Therapy", "Occupational Therapy"],                      # Rehab/Outpatient Facility
    "D010": ["Foot Exam", "Diabetic Foot Care"],                               # Podiatry Contractor
    "D011": ["Eye Exam", "Retinal Scan", "Vision Test"],                       # Vision Services
    "D012": ["Power wheelchair", "Custom Orthotics", "Wheelchair Repair"],     # DME Contractor – Mobility
    "D013": ["Respiratory assist device", "CPAP Setup", "Ventilator Tuning"],  # DME Contractor – Respiratory
    "D014": ["Ambulance Ride", "Transport without destination log"],           # Private Ambulance Contractor
    "D015": ["Lab Panel", "Genetic Testing", "High-cost genetic test"],        # Specialty Lab
    "D016": ["Non-emergency transport labeled as emergency", "Multiple pickups"], # Transport Fraud Risk Contractor
}


# ========= Standard Billing Values =========

standard_service_values = {
    "Blood Pressure Check": (20, 50),
    "Basic X-Ray": (60, 150),
    "Chest X-Ray": (70, 160),
    "Chest CT": (400, 800),
    "MRI": (900, 1500),
    "Brain scan": (950, 1600),
    "Colonoscopy": (300, 700),
    "Ultrasound": (200, 600),
    "EKG": (50, 120),
    "Basic EKG": (45, 110),
    "Cognitive Test": (100, 300),
    "Neurological Exam": (150, 350),
    "Blood Panel": (100, 250),
    "Lab Panel": (100, 250),
    "Blood Glucose Test": (15, 40),
    "Foot Exam": (30, 90),
    "Eye Exam": (50, 150),
    "Prostate Exam": (75, 200),
    "Urinalysis": (20, 70),
    "Physical Therapy": (100, 300),
    "Cardiology Referral": (150, 400),
    "Basic Physical": (80, 180),
    "Vision Test": (30, 75),
    "Mammogram": (250, 450),
    "Oxygen Delivery": (150, 300),
    "Nebulizer Setup": (100, 250),
    "Surgery": (1500, 5000),
    "Advanced Imaging": (1000, 2000),
    "X-Ray": (60, 150)
}

# ========= Registered Homebound Patients =========
# Patients who are confirmed as homebound and eligible for home health services
homebound_registry = {
    "P009",
    "P011"
}

# Screening CPTs
screening_cpts = {
    'Colonoscopy',
    'Lipid Panel',
    'Mammogram',
    'Vision Test',
    'Hearing Test',
    'Basic Physical',
    'Blood Panel',
    'Vaccination'
}

# Clinical Intervals (days between repeated services)
clinical_intervals = {
    'MRI': 30,
    'CBC': 15,
    'CT Abdomen': 60,
    'Blood Glucose Test': 7,
    'X-Ray': 14,
    'EKG': 30,
    'Physical Therapy': 2,
    'Chest X-Ray': 30,
    'Urinalysis': 10,
    'Thyroid Panel': 90
}

# Low-Severity Diagnoses
low_severity_dx = {
    'Common Cold',
    'Flu',
    'Allergic Rhinitis',
    'Tension Headache',
    'Viral Gastroenteritis',
    'Mild Fatigue',
    'Cough',
    'Back Strain',
    'Headache NOS'
}

# CPT–ICD Maximum Expected Frequency
cpt_icd_frequency = {
    ('Physical Therapy', 'M54 (Back Pain)'): 12,
    ('CBC', 'R53 (Malaise and fatigue)'): 6,
    ('MRI', 'R51 (Headache)'): 2,
    ('X-Ray', 'J18 (Pneumonia)'): 3,
    ('EKG', 'I10 (Hypertension)'): 4,
    ('Blood Glucose Test', 'E11 (Type 2 Diabetes)'): 12,
    ('Colonoscopy', 'Z12 (Screening)'): 1,
    ('Prostate Exam', 'N40 (Benign Prostatic Hyperplasia)'): 1,
    ('Basic Physical', 'Z00 (General Medical Exam)'): 1,
    ('Thyroid Panel', 'R53 (Malaise and fatigue)'): 2
}

compatible_map = {
    ('J18 (Pneumonia)', 'Chest CT'): 0.9,
    ('J18 (Pneumonia)', 'X-Ray'): 0.85,
    ('J18 (Pneumonia)', 'Blood Panel'): 0.7,

    ('M54 (Back Pain)', 'Physical Therapy'): 0.85,
    ('M54 (Back Pain)', 'MRI'): 0.75,
    ('M54 (Back Pain)', 'X-Ray'): 0.6,

    ('R07 (Chest Pain)', 'EKG'): 0.8,
    ('R07 (Chest Pain)', 'Chest X-Ray'): 0.7,
    ('R07 (Chest Pain)', 'Cardiology Referral'): 0.85,

    ('R53 (Malaise and fatigue)', 'CBC'): 0.75,
    ('R53 (Malaise and fatigue)', 'Thyroid Panel'): 0.65,
    ('R53 (Malaise and fatigue)', 'Physical Exam'): 0.7,

    ('E11 (Type 2 Diabetes)', 'Blood Glucose Test'): 0.9,
    ('E11 (Type 2 Diabetes)', 'Foot Exam'): 0.8,
    ('E11 (Type 2 Diabetes)', 'Eye Exam'): 0.75,

    ('I10 (Hypertension)', 'Blood Pressure Check'): 0.9,
    ('I10 (Hypertension)', 'EKG'): 0.75,
    ('I10 (Hypertension)', 'Basic X-Ray'): 0.5,

    ('F03 (Dementia)', 'Cognitive Test'): 0.9,
    ('F03 (Dementia)', 'Neurological Exam'): 0.85,
    ('F03 (Dementia)', 'Brain scan'): 0.75,

    ('Z12 (Screening)', 'Colonoscopy'): 0.9,
    ('Z12 (Screening)', 'Mammogram'): 0.9,
    ('Z12 (Screening)', 'Blood Panel'): 0.6,

    ('Z00 (General Medical Exam)', 'Basic Physical'): 0.9,
    ('Z00 (General Medical Exam)', 'Vision Test'): 0.7,
    ('Z00 (General Medical Exam)', 'Vaccination'): 0.65,

    ('R10 (Abdominal Pain)', 'Abdominal Ultrasound'): 0.85,
    ('R10 (Abdominal Pain)', 'CT Abdomen'): 0.8,
    ('R10 (Abdominal Pain)', 'Urinalysis'): 0.7,

    ('R51 (Headache)', 'Neurological Exam'): 0.8,
    ('R51 (Headache)', 'MRI'): 0.75,
    ('R51 (Headache)', 'Blood Pressure Check'): 0.6,

    ('N40 (Benign Prostatic Hyperplasia)', 'Prostate Exam'): 0.9,
    ('N40 (Benign Prostatic Hyperplasia)', 'Urinalysis'): 0.75,

    ('Z09 (Follow-up exam after treatment)', 'Follow-up Visit'): 0.85,
    ('Z09 (Follow-up exam after treatment)', 'Lab Recheck'): 0.75,

    ('Z01 (Encounter for other special exam)', 'Vision Test'): 0.75,
    ('Z01 (Encounter for other special exam)', 'Hearing Test'): 0.75,
    ('Z01 (Encounter for other special exam)', 'Basic Physical'): 0.65
}

# ========= Diagnosis Severity Map ==========

diagnosis_severity = {
    "J18 (Pneumonia)": 0.5,
    "F03 (Dementia)": 0.6,
    "Z12 (Screening)": 0.1,
    "I10 (Hypertension)": 0.4,
    "E11 (Type 2 Diabetes)": 0.5,
    "N40 (Benign Prostatic Hyperplasia)": 0.4,
    "M54 (Back Pain)": 0.3,
    "R07 (Chest Pain)": 0.7,
    "R51 (Headache)": 0.3,
    "Z00 (General Medical Exam)": 0.1,
    "R10 (Abdominal Pain)": 0.6,
    "Z01 (Encounter for other special exam)": 0.1,
    "R53 (Malaise and fatigue)": 0.2,
    "Z09 (Follow-up exam after treatment)": 0.1,
    "R63 (Symptoms related to nutrition/metabolism)": 0.4
}


# ========= Service Severity Map ===============

service_severity = {
    "Chest CT": 0.7,
    "X-Ray": 0.3,
    "Blood Panel": 0.2,
    "Cognitive Test": 0.4,
    "Neurological Exam": 0.6,
    "Brain scan": 0.8,
    "Colonoscopy": 0.5,
    "Mammogram": 0.4,
    "Blood Pressure Check": 0.1,
    "EKG": 0.2,
    "Basic X-Ray": 0.3,
    "Blood Glucose Test": 0.2,
    "Foot Exam": 0.1,
    "Eye Exam": 0.2,
    "Prostate Exam": 0.4,
    "Urinalysis": 0.2,
    "Physical Therapy": 0.5,
    "MRI": 0.8,
    "Chest X-Ray": 0.3,
    "Cardiology Referral": 0.6,
    "Basic Physical": 0.1,
    "Vision Test": 0.1,
    "Vaccination": 0.1,
    "Abdominal Ultrasound": 0.5,
    "CT Abdomen": 0.7,
    "CBC": 0.2,
    "Thyroid Panel": 0.3,
    "Physical Exam": 0.1,
    "Follow-up Visit": 0.1,
    "Imaging Follow-up": 0.3,
    "Lab Recheck": 0.2,
    "Nutrition Assessment": 0.2,
    "Metabolic Panel": 0.3
}

incompatible_pairs = [
  # Imaging
  ["Chest CT", "Chest X-Ray"],
  ["Abdominal CT", "Abdominal Ultrasound"],
  ["MRI Brain", "Brain CT"],

  # Labs
  ["Basic Blood Panel", "CBC"],
  ["Comprehensive Metabolic Panel", "Basic Metabolic Panel"],
  ["Blood Panel", "Lab Panel"],

  # Screenings
  ["Screening Mammogram", "Diagnostic Mammogram"],
  ["Routine Colonoscopy", "Follow-up Colonoscopy"],
  ["General Medical Exam", "Preventive Health Exam"],

  # Cognitive/Neuro
  ["Cognitive Test", "Neurological Exam"],
  ["Cognitive Test", "Brain MRI"]
]


# ========= Sample Presence Logs for In-person Visits =========
presence_logs = get_presence_logs()

# ========= Sample Presence Logs for Telehealth or Remote Services =========
telehealth_presence_logs = get_telehealth_presence_logs()

# ========= a service was actually provided # =========
evidence_logs = get_evidence_logs()





