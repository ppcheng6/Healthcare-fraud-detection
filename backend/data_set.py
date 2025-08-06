"""
data_set.py — Configuration Module for FraudShield AI

Defines:
- Static IDs for patients, providers, and referrals
- Mapping of diagnoses to CPT/HCPCS services
- Role-based service authorization
- Service severity levels and limits
- Clinical rules: intervals, mutual exclusivity, and phantom billing
- Presence/eligibility datasets for rule-based validation

Used across:
- rule_engine.py
- evaluate.py
- historical_data_generator.py
"""

# ========== Provider IDs ==========
provider_ids = ['DR370', 'DR969', 'DR943', 'DR422', 'DR770', 'DR454', 'DR913', 'DR997', 'DR467', 'DR810']

# ========== Referral Providers ==========
Referrals = ['DR237', 'DR204', 'DR290', 'DR299', 'DR260', 'DR298', 'DR249', 'DR234', 'DR227', 'DR215',
             'DR292', 'DR271', 'DR216', 'DR295', 'DR205', 'DR225', 'DR250', 'DR265', 'DR248',
             'DR288', 'DR214', 'DR281']

# ========== Patient IDs ==========
patient_ids = [
    'P9195', 'P5401', 'P3164', 'P3276', 'P2702', 'P7100', 'P8861', 'P1848', 'P5397', 'P4448',
    'P9601', 'P5821', 'P8082', 'P7124', 'P6028', 'P3248', 'P8136', 'P1801', 'P3204', 'P5339',
    'P5944', 'P4627', 'P3494', 'P4996', 'P8719', 'P2270', 'P2539', 'P7643', 'P2334', 'P6622',
    'P4912', 'P1690', 'P7683', 'P2249', 'P4815', 'P4074', 'P4190', 'P1550', 'P5646', 'P4239'
]

# ========== Diagnosis–Service Map ==========
diagnosis_service_map = {
    "R07.9": ["99213", "G2012", "E0110"],         # Chest pain, unspecified
    "Z79.891": ["99213", "G2012", "E0110"],       # Long term opioid use
    "B34.2": ["99213", "G2012", "E0110"],         # Coronavirus infection
    "M54.5": ["99213", "99457", "G2012", "A9279"],# Low back pain + remote monitoring
    "F11.20": ["99213", "A9279", "H0032"],        # Opioid dependence
}
diagnoses = list(diagnosis_service_map.keys())
services = [item for sublist in diagnosis_service_map.values() for item in sublist]

# ========= Provider Roles =========
provider_roles = {
    "DR001": "doctor",
    "DR002": "radiologist",
    "DR003": "nurse",
    "DR004": "gastroenterologist",
    "DR005": "pulmonologist",
    "DR006": "pharmacist",
    "DR007": "lab technician",
    "DR008": "imaging technician",
    "DR009": "ambulance driver",
    "DR010": "home health nurse",
    "DR011": "surgeon",
    "DR012": "general practitioner",
    "DR013": "cardiologist",
    "DR014": "neurologist",
    "DR015": "contractor",
}

# ========= Services authorized by role =========
allowed_roles = {
    service: [
        "doctor", "radiologist", "nurse", "gastroenterologist", "pharmacist", "lab technician",
        "imaging technician", "ambulance driver", "surgeon", "general practitioner",
        "cardiologist", "neurologist", "hospital1", "hospital2"
    ]
    for service in [
        "Chest CT", "X-Ray", "Blood Panel", "Cognitive Test", "Neurological Exam",
        "Brain scan", "Colonoscopy", "Mammogram", "Blood Pressure Check", "EKG",
        "Basic X-Ray", "Blood Glucose Test", "Foot Exam", "Eye Exam", "Prostate Exam",
        "Urinalysis", "Physical Therapy", "MRI", "Chest X-Ray", "Cardiology Referral",
        "Basic Physical", "Vision Test"
    ]
}

# ========== Place of Service Codes ==========
POSs = ['11', '21', '31']

# ========= Presence/Eligibility Checks =========
absent_datasets = {
    "revoked_beneficiaries": {"P0001", "P0012"},
    "deceased_patients": {"P0015"},
    "revoked_providers": {"DR013"},
    "absent_patients": {"P0005", "P0064"},
    "absent_providers": {"DR011"}
}

# ========== CPT Value Map ==========
cpt_value_map = {
    "Low": ["71250", "71020", "80050", "96116", "96118", "70551", "45378", "E0110", "A9279"],
    "Medium": ["77067", "93784", "93000", "72020", "82947", "11719", "92014", "52601", "81001",
               "97110", "70551", "99213"],
    "High": ["99457", "G2012", "99213", "H0032", "70551", "71020", "93000", "93010",
             "96116", "93784", "99385", "99173", "90714"]
}

# ========== CPT–ICD Frequency Limits ==========
cpt_icd_frequency = {
    ("R07.9", "93000"): 3,
    ("R10.9", "76700"): 2,
    ("M54.5", "97110"): 12,
    ("E11.9", "82947"): 4,
    ("I10", "93784"): 1,
    ("N40.0", "52601"): 1,
    ("Z12.11", "45378"): 1,
    ("F03.90", "96116"): 2,
    ("J18.9", "71020"): 1,
    ("R51", "70450"): 2,
    ("Z00.00", "99385"): 1,
    ("Z01.00", "99173"): 1,
    ("R53.83", "80050"): 4,
    ("Z09", "99214"): 2,
    ("R63.4", "82947"): 4
}

# ========== Diagnosis & Service Severity ==========
diagnosis_severity = {
    "R07.9": 0.5,
    "M54.5": 0.2,
    "Z79.891": 0.3,
    "B34.2": 0.1,
    "F11.20": 0.7
}

service_severity = {
    "99457": 0.7,
    "99213": 0.5,
    "E0110": 0.3,
    "G2012": 0.4,
    "A9279": 0.3,
    "H0032": 0.8
}

# ========== Mutually Exclusive Services ==========
mutually_exclusive_services = [
    ["71250", "71020"], ["74150", "76700"], ["70551", "70450"],
    ["80050", "85025"], ["80053", "80048"], ["77067", "77066"],
    ["96116", "70551"]
]

# ========== Clinical Intervals (min days between repeated services) ==========
clinical_intervals = {
    "E0110": 180,
    "A9279": 30,
    "G2012": 7,
    "99457": 30,
    "99213": 30,
    "H0032": 90
}

# ========== Screening CPTs ==========
screening_cpts = {"99213", "H0032"}

# ========== Phantom Billing Red Flag ==========
PHANTOM_BILLING_UNPERFORMED_SERVICES = {
    'Service Justification': 'Missing'
}
