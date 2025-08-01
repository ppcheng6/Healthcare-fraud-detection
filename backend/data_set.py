# ========================================
# data_set.py - Auto-generated Config File
# ========================================


# ========== Provider IDs ==========
provider_ids =  ['DR370', 'DR969', 'DR943', 'DR422', 'DR770', 'DR454', 'DR913', 'DR997', 'DR467', 'DR810']


# ========== Second Providers (Not in CSV) ==========
Referrals = ['DR237', 'DR204', 'DR290', 'DR299', 'DR260', 'DR298', 'DR249', 'DR234', 'DR227', 'DR215',
             'DR227', 'DR292', 'DR271', 'DR216', 'DR295', 'DR205', 'DR225', 'DR250', 'DR265', 'DR248',
             'DR288', 'DR214', 'DR281', 'DR265', 'DR292']

# ========== Patient IDs ==========
patient_ids = ['P9195', 'P5401', 'P3164', 'P3276', 'P2702', 'P7100', 'P8861', 'P1848', 'P5397', 'P4448',
               'P9601', 'P5821', 'P8082', 'P7124', 'P6028', 'P3248', 'P8136', 'P1801', 'P3204', 'P5339', 
               'P5944', 'P4627', 'P3494', 'P4996', 'P8719', 'P2270', 'P2539', 'P7643', 'P2334', 'P6622', 
               'P4912', 'P1690', 'P7683', 'P2249', 'P4815', 'P4074', 'P4190', 'P1550', 'P5646', 'P4239']

# ========== Diagnosis–Service Map ==========
diagnosis_service_map = {
    "R07.9": ["99213", "G2012", "E0110"],                # Chest pain, unspecified
    "Z79.891": ["99213", "G2012", "E0110"],              # Long term (current) use of opiate analgesic
    "B34.2": ["99213", "G2012", "E0110"],                # Coronavirus infection, unspecified
    "M54.5": ["99213", "99457", "G2012", "A9279"],       # Low back pain with remote monitoring device
    "F11.20": ["99213", "A9279", "H0032"],               # Opioid dependence: office visit, remote monitor, mental health service
}

diagnoses = list(diagnosis_service_map.keys())
services = [item for sublist in diagnosis_service_map.values() for item in sublist]

# ========= Provider Role Definitions =========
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

# ========== Place of Service Codes ==========
POSs = ['11', '21', '31']

# ========= Datasets for Eligibility and Presence Checks =========

absent_datasets = {
    "revoked_beneficiaries": {"P0001", "P0012"},
    "deceased_patients": {"P0015"},
    "revoked_providers": {"DR013"},
    "absent_patients": {"P0005", "P0064"},
    "absent_providers": {"DR011"}
}

# ========== CPT Value Map ==========
cpt_value_map = {
    "Low": [
        "71250",   # Chest CT
        "71020",   # X-Ray, Chest 2 views
        "80050",   # Blood Panel, General Health Panel
        "96116",   # Cognitive Test (Neurobehavioral status exam)
        "96118",   # Neuropsychological testing
        "70551",   # Brain scan MRI
        "45378",   # Colonoscopy, diagnostic
        "E0110",   # Crutches
        "A9279"    # Monitoring device (non-covered)
    ],
    "Medium": [
        "77067",   # Mammogram, screening bilateral
        "80050",   # Blood Panel
        "93784",   # Ambulatory BP monitor
        "93000",   # EKG, routine with interpretation
        "72020",   # Basic X-Ray, spine
        "82947",   # Blood Glucose Test
        "11719",   # Foot Exam
        "92014",   # Eye Exam, established patient
        "52601",   # Prostate Exam (TURP)
        "81001",   # Urinalysis
        "97110",   # Physical Therapy
        "70551",   # MRI, brain
        "99213",   # Office visit, established patient
        
    ],
    "High": [
        "99457",   # Remote physiologic monitoring management 
        "G2012",   # Virtual check-in ###
        "99213",   # Office visit, established patient – routine, low-risk ###
        "H0032",    # Mental health service plan development
        "70551",   # MRI
        "71020",   # X-Ray
        "93000",   # EKG
        "93010",   # Cardiology Referral (EKG interpretation only)
        "96116",   # Neurological Exam
        "93784",   # Blood Pressure Check
        "99385",   # Basic Physical, preventive
        "99173",   # Vision Test
        "90714"    # Vaccination, Td
    ]
}


# ========== CPT–ICD Frequency Counts ==========
cpt_icd_frequency = {
    ("R07.9", "93000"): 3,   # EKG for Chest Pain: max 3 per month
    ("R10.9", "76700"): 2,   # Abdominal Ultrasound for Abdominal Pain: max 2 per month
    ("M54.5", "97110"): 12,  # Physical Therapy for Back Pain: up to 12 per month
    ("E11.9", "82947"): 4,   # Glucose Test for Type 2 Diabetes: up to 4 per month
    ("I10", "93784"): 1,     # Amb BP Monitor for Hypertension: 1 per 6 months
    ("N40.0", "52601"): 1,   # Prostate Surgery Consult for BPH: once per treatment episode
    ("Z12.11", "45378"): 1,  # Colonoscopy Screening: once per 10 years
    ("F03.90", "96116"): 2,  # Cognitive Testing for Dementia: up to 2 per year
    ("J18.9", "71020"): 1,   # Chest X-ray for Pneumonia: once per episode
    ("R51", "70450"): 2,     # Brain CT for Headache: up to 2 per year
    ("Z00.00", "99385"): 1,  # Preventive Visit for General Medical Exam: once per year
    ("Z01.00", "99173"): 1,  # Vision Test for Special Exam: once per year
    ("R53.83", "80050"): 4,  # General Health Panel for Fatigue: up to 4 per year
    ("Z09", "99214"): 2,     # Follow-up Visit: up to 2 per episode
    ("R63.4", "82947"): 4    # Glucose Test for Abnormal Weight Loss: up to 4 per month
}

# ========== Diagnosis & Service Severity ==========
diagnosis_severity = {
    "R07.9": 0.5,   # Chest Pain, unspecified – concerning but often non-cardiac
    "M54.5": 0.2,   # Low Back Pain – very common and usually not urgent
    "Z79.891": 0.3, # Long-term use of opiate analgesic – indicative of chronic pain with dependency risk
    "B34.2": 0.1,   # Coronavirus infection, unspecified – likely mild if unspecified
    "F11.20": 0.7   # Opioid dependence, uncomplicated – high risk for relapse and healthcare burden
}

service_severity = {
    "99457": 0.7,   # Remote physiologic monitoring management – moderate involvement, ongoing care
    "99213": 0.5,   # Office visit, established patient – routine, low-risk
    "E0110": 0.3,   # Crutches – durable medical equipment, minimal clinical risk
    "G2012": 0.4,   # Virtual check-in – minor but useful interaction, low clinical risk
    "A9279": 0.3,   # Monitoring device, non-covered – limited impact, low severity
    "H0032": 0.8    # Mental health service plan development – planning for potentially high-impact care
}


# ========== mutually exclusive services ==========

mutually_exclusive_services = [
    ["71250", "71020"],  # Chest CT vs. Chest X-ray: can't bill both for same episode
    ["74150", "76700"],  # Abdomen CT vs. Abdomen Ultrasound: same region
    ["70551", "70450"],  # Brain MRI vs. Brain CT: can't bill both same day
    ["80050", "85025"],  # General Health Panel vs. CBC
    ["80053", "80048"],  # CMP vs. BMP: overlapping tests
    ["77067", "77066"],  # Screening vs. Diagnostic mammogram
    ["96116", "70551"]   # Cognitive test vs. Brain MRI: if duplicate medical necessity
]


# ======= Clinical Intervals (days between repeated services) =======

clinical_intervals = {
    "E0110": 180,  # Crutches – durable equipment, rarely needs short-term follow-up
    "A9279": 30,   # Monitoring device, non-covered – often reviewed monthly if in use
    "G2012": 7,    # Virtual check-in – short-term follow-up
    "99457": 30,   # Remote monitoring management – monthly service
    "99213": 30,   # Office visit – typical follow-up
    "H0032": 90    # Mental health service plan – reviewed quarterly
}

# ========= Screening CPTs ============
screening_cpts = {
    "99213",  # (Conditional) may include screening during routine office visit
    "H0032",  # (Conditional) may involve mental health screening
}

#========== ============
PHANTOM_BILLING_UNPERFORMED_SERVICES = {
    'Service Justification': 'Missing'
}


