import pandas as pd

# ========= Provider Role Definitions =========
provider_roles = {
    "D001": "doctor",                 # General doctor — may refer to any licensed medical physician
    "D002": "radiologist",           # Specialist in medical imaging (e.g., CT, MRI, X-rays)
    "D003": "nurse",                 # General nurse — typically assists with care but not all procedures
    "D004": "gastroenterologist",    # Specialist for digestive system issues (e.g., colonoscopy)
    "D005": "pulmonologist",         # Lung and respiratory specialist (e.g., Chest CT for pneumonia)
    "D006": "pharmacist",            # Dispenses medications, checks prescriptions for errors
    "D007": "lab technician",        # Handles lab tests such as blood panels or urinalysis
    "D008": "imaging technician",    # Operates imaging machinery but doesn’t interpret results
    "D009": "ambulance driver",      # Handles patient transport — relevant for ambulance fraud
    "D010": "home health nurse",     # Provides care in a patient’s home (e.g., nursing homes, homebound care)
    "D011": "surgeon",               # Performs surgeries — high-value, high-risk procedures
    "D012": "general practitioner",  # Broad-scope physician, often first point of contact
    "D013": "cardiologist",          # Heart specialist — handles chest pain, EKG, referrals
    "D014": "neurologist",           # Nervous system specialist — evaluates cognitive, neurological issues
    "D015": "contractor",             # Non-staff provider, possibly with limited or scoped service authorization
    "H001": "hospital1",
    "H002": "hospital2"
}
# ========= Provider IDs =========
provider_ids = list(provider_roles.keys())

# ========= Patient IDs =========
# Unique patient identifiers in the system
patient_ids = [
    'P001', 'P002', 'P003', 'P004', 'P005', 'P006', 'P007', 'P008',
    'P009', 'P010', 'P011', 'P012', 'P013', 'P014', 'P015', 'P016'
]

# ========= Medical Necessity Mapping =========

# Which services are appropriate (medically justified) for each diagnosis
diagnosis_service_map = {
    "J18": ["Chest CT", "X-Ray", "Blood Panel"],                     # Pneumonia
    "F03": ["Cognitive Test", "Neurological Exam", "Brain scan", "Blood Panel"],  # Dementia
    "Z12": ["Colonoscopy", "Mammogram", "Blood Panel"],              # Screening
    "I10": ["Blood Pressure Check", "EKG", "Basic X-Ray"],           # Hypertension
    "E11": ["Blood Glucose Test", "Foot Exam", "Eye Exam"],          # Diabetes
    "N40": ["Prostate Exam", "Urinalysis"],                          # Benign Prostatic Hyperplasia
    "M54": ["Physical Therapy", "MRI", "X-Ray"],                     # Back pain
    "R07": ["EKG", "Chest X-Ray", "Cardiology Referral"],            # Chest pain
    "R51": ["Neurological Exam", "MRI", "Blood Pressure Check"],     # Headache
    "Z00": ["Basic Physical", "Vision Test", "Vaccination"]          # General exam
}

# ========= Diagnosis Codes (ICD) =========
# Medical conditions relevant for rule evaluation 
diagnoses = list(diagnosis_service_map.keys()) 

# ========= Medical Services =========
# Services billed in medical claims — used for validation against diagnoses and roles
services = [item for sublist in diagnosis_service_map.values() for item in sublist]

# ========= Locations =========
# Facility types or places where services are claimed to have occurred
locations = ['Clinic A', 'Clinic B', 'Hospital X']

# ========= Datasets for Eligibility and Presence Checks =========

absent_datasets = {
    "revoked_beneficiaries": {"P001", "P012"},   # Patients whose benefits have been revoked
    "deceased_patients": {"P015"},             # Patients reported as deceased
    "revoked_providers": {"D013"},       # Providers whose license or credential has been revoked
    "absent_patients": {"P001", "P014"},         # Patients not recorded as present in any logs
    "absent_providers": {"D011"}               # Providers not recorded as present
}

# ========= CPT Cost Tiers =========

# Mapping of service cost levels to service types
cpt_value_map = {
    "Low": ["Chest CT", "X-Ray", "Blood Panel", "Cognitive Test", "Neurological Exam", "Brain scan", "Blood Panel","Colonoscopy"],
    "Medium": ["Mammogram", "Blood Panel",  "Blood Pressure Check", "EKG", "Basic X-Ray", "Blood Glucose Test", "Foot Exam", "Eye Exam", "Prostate Exam", "Urinalysis", "Physical Therapy", "MRI"],
    "High": ["Physical Therapy", "MRI", "X-Ray", "EKG", "Chest X-Ray", "Cardiology Referral", "Neurological Exam", "MRI", "Blood Pressure Check", "Basic Physical", "Vision Test", "Vaccination"]
}

# ========= Known Fraud Pattern Signatures =========

pattern_signatures = [
    {"Diagnosis": "J18", "Type of service": "Brain scan"},                 # Irrelevant test for pneumonia
    {"Provider ID": "D009", "Type of service": "MRI", "Location": "Clinic A"},  # Expensive test in low-resource clinic
    {"Diagnosis": "Z00", "Type of service": "Advanced Imaging"},          # High-cost test for a general checkup
    {"Diagnosis": "F03", "Type of service": "Chest CT"},                  # Unrelated service for dementia
    {"Location": "Hospital X", "Type of service": "Ambulance Ride", "Referrer ID": "D123"}  # Self-referral pattern
]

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


# ========= Known Suspicious Flags by Healthcare Sector =========

known_sector_flags = {
    "ambulance": [
        "Multiple pickups",
        "Round-trip on same day",
        "Transport without destination log",
        "Non-emergency transport labeled as emergency"
    ],
    "dme": [
        "Power wheelchair",
        "Respiratory assist device",
        "Portable oxygen",
        "Repeated orthotics"
    ],
    "pharmacy": [
        "High-cost opioid",
        "Duplicate prescription",
        "Early refill",
        "Multiple pharmacies same day"
    ],
    "lab": [
        "Unbundled panel",
        "Repeat blood panel",
        "High-cost genetic test",
        "Unknown lab source"
    ],
    "imaging": [
        "Repeat MRI",
        "Multiple body scans same visit",
        "Imaging without referral",
        "Non-standard code usage"
    ],
    "home_health": [  # Also used for nursing home/home care fraud
        "Daily nurse visits",
        "Extended hours with no notes",
        "Home care for mobile patient",
        "No recent physician visit",
        "In-home care despite recent clinic visit",
        "Billing for overnight care without patient condition notes"
    ]
}
# ========= Registered Homebound Patients =========
# Patients who are confirmed as homebound and eligible for home health services
homebound_registry = {
    "P009",
    "P011"
}

# ========= Sample Presence Logs for In-person Visits =========
presence_logs = pd.read_csv("data/presence_logs.csv")

# ========= Sample Presence Logs for Telehealth or Remote Services =========
telehealth_presence_logs = pd.read_csv("data/telehealth_presence_logs.csv")

# ========= a service was actually provided # =========
evidence_logs = pd.read_csv("data/evidence_logs.csv") 




