# backend/load_ai_models.py

import os
import joblib
from datetime import datetime

MODEL_DIR = "models"

# List of models and label encoders to load with versioning
MODEL_CONFIG = {
    "upcoding": ("rf_upcoding_model.pkl", "label_upcoding.pkl"),
    "lab_testing": ("rf_lab_testing_model.pkl", "label_lab_testing.pkl"),
    "dme": ("rf_dme_model.pkl", "label_dme.pkl"),
    "hospice_home": ("rf_hospice_home_model.pkl", "label_hospice_home.pkl"),
    "false_claims": ("rf_false_claims_model.pkl", "label_false_claims.pkl"),
    "grant_research": ("rf_grant_research_model.pkl", "label_grant_research.pkl"),
    "kickbacks": ("rf_kickbacks_model.pkl", "label_kickbacks.pkl"),
    "money_laundering": ("rf_money_laundering_model.pkl", "label_money_laundering.pkl"),
    "rpm_telemedicine": ("rf_rpm_telemedicine_model.pkl", "label_rpm_telemedicine.pkl"),
    "software_claims": ("rf_software_claims_model.pkl", "label_software_claims.pkl"),
    "prescription": ("rf_prescription_model.pkl", "label_prescription.pkl"),
    "identity": ("rf_identity_model.pkl", "label_identity.pkl"),
    "covid": ("rf_covid_model.pkl", "label_covid.pkl"),
    "other": ("rf_other_model.pkl", "label_other.pkl"),
}

def load_model_with_metadata(model_path):
    """Load model or metadata-wrapped model."""
    try:
        obj = joblib.load(model_path)
        if isinstance(obj, dict) and "model" in obj:
            return obj["model"], {
                "version": obj.get("version", "1.0.0"),
                "author": obj.get("author", "unknown"),
                "saved_at": obj.get("saved_at", "unknown")
            }
        else:
            return obj, {
                "version": "raw",
                "author": "n/a",
                "saved_at": "unknown"
            }
    except Exception as e:
        print(f"❌ Failed to load {model_path}: {e}")
        return None, {}

# Load all models and label encoders
MODELS = {}

for key, (model_file, label_file) in MODEL_CONFIG.items():
    model_path = os.path.join(MODEL_DIR, model_file)
    label_path = os.path.join(MODEL_DIR, label_file)

    model, metadata = load_model_with_metadata(model_path)
    label_encoder = joblib.load(label_path) if os.path.exists(label_path) else None

    MODELS[key] = {
        "model": model,
        "label_encoder": label_encoder,
        "metadata": metadata
    }

    print(f"✅ Loaded: {key} | Version: {metadata.get('version')} | Date: {metadata.get('saved_at')}")
