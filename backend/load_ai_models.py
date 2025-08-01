import joblib

# Upcoding fraud
model = "models/rf_upcoding_model.pkl"
label_encode = "models/label_upcoding.pkl"

rf_upcoding = joblib.load(model)
le_upcoding  = joblib.load(label_encode)

# lab_testing_fraud
model = "models/rf_lab_testing_model.pkl"
label_encode = "models/label_lab_testing.pkl"

rf_lab_testing = joblib.load(model)
le_lab_testing  = joblib.load(label_encode)

# dme_fraud
model = "models/rf_dme_model.pkl"
label_encode = "models/label_dme.pkl"

rf_dme = joblib.load(model)
le_dme  = joblib.load(label_encode)

# hospice_home fraud
model = "models/rf_hospice_home_model.pkl"
label_encode = "models/label_hospice_home.pkl"

rf_hospice_home = joblib.load(model)
le_hospice_home  = joblib.load(label_encode)

# false_claims_act_check
model = "models/rf_false_claims_model.pkl"
label_encode = "models/label_false_claims.pkl"

rf_false_claims = joblib.load(model)
le_false_claims  = joblib.load(label_encode)

# grant_research_fraud_check
model = "models/rf_grant_research_model.pkl"
label_encode = "models/label_grant_research.pkl"

rf_grant_research = joblib.load(model)
le_grant_research  = joblib.load(label_encode)

# kickback_referral_check
model = "models/rf_kickbacks_model.pkl"
label_encode = "models/label_kickbacks.pkl"

rf_kickbacks = joblib.load(model)
le_kickbacks  = joblib.load(label_encode)

# money_laundering_check
model = "models/rf_money_laundering_model.pkl"
label_encode = "models/label_money_laundering.pkl"

rf_money_laundering = joblib.load(model)
le_money_laundering  = joblib.load(label_encode)

# rpm_telehealth_check
model = "models/rf_rpm_telemedicine_model.pkl"
label_encode = "models/label_rpm_telemedicine.pkl"

rf_rpm_telemedicine = joblib.load(model)
le_rpm_telemedicine  = joblib.load(label_encode)

# claims_system_fraud_check
model = "models/rf_software_claims_model.pkl"
label_encode = "models/label_software_claims.pkl"

rf_software_claims = joblib.load(model)
le_software_claims  = joblib.load(label_encode)

# prescription_fraud_check
model = "models/rf_prescription_model.pkl"
label_encode = "models/label_prescription.pkl"

rf_prescription = joblib.load(model)
le_prescription  = joblib.load(label_encode)

# identity_patient_fraud_check
model = "models/rf_identity_model.pkl"
label_encode = "models/label_identity.pkl"

rf_identity = joblib.load(model)
le_identity  = joblib.load(label_encode)

# covid_19_fraud_check
model = "models/rf_covid_model.pkl"
label_encode = "models/label_covid.pkl"

rf_covid = joblib.load(model)
le_covid  = joblib.load(label_encode)

# other_fraud_check
model = "models/rf_other_model.pkl"
label_encode = "models/label_other.pkl"

rf_other = joblib.load(model)
le_other  = joblib.load(label_encode)


