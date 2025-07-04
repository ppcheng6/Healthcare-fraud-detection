# tests/test_pipeline.py

import pytest
import pandas as pd
import numpy as np

import sys
import os

# Add root folder to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


from ai_model import normalize, kickback_scheme
from backend.evaluate import evaluate_full_pipeline
from rule_engine import load_rules, load_waste_abuse_rules
from load_historical_data import load

history_df_ = load()

# Simulated small historical dataset for AI models
@pytest.fixture
def mock_history_df():
    return pd.DataFrame({
        'patient_id': ['P001', 'P002', 'P003', 'P001'],
        'provider_id': ['D001', 'D001', 'D002', 'D001'],
        'Vendor': ['LabA', 'LabB', 'LabA', 'LabA'],
        'icd_code': ['J18 (Pneumonia)', 'J18 (Pneumonia)', 'F03 (Dementia)', 'J18 (Pneumonia)'],
        'cpt_code': ['Chest CT', 'Chest CT', 'Cognitive Test', 'Chest CT'],
        'service_date': pd.to_datetime(['2023-01-01', '2023-01-05', '2023-01-07', '2023-01-10']),
    })


def test_normalize_edge_cases():
    # Normal range
    assert normalize(5, 0, 10) == 0.5

    # Zero division protection
    assert normalize(1, 1, 1) == 0.0


def test_kickback_scheme_basic(mock_history_df):
    score = kickback_scheme(mock_history_df)
    assert 0.0 <= score <= 1.0  # Should be normalized


def test_evaluate_full_pipeline_output_structure():
    data = {
        "Patient ID": "P001",
        "Provider ID": "D001",
        "Date": "2023-01-12",
        "Time": "0:00",
        "Diagnosis": "J18 (Pneumonia)",
        "Type of service": "Chest CT",
    }
    result, history_df = evaluate_full_pipeline(history_df_, data)

    assert "fraud_score" in result
    assert "waste_score" in result
    assert "abuse_score" in result
    assert isinstance(result['fraud_score'], (int, float))


def test_rules_yaml_integrity():
    rules = load_rules('rules.yaml')
    assert 'tier1' in rules
    assert isinstance(rules['tier1'], list)


def test_waste_abuse_rules_yaml_integrity():
    rules = load_waste_abuse_rules('waste_abuse_rules.yaml')
    assert isinstance(rules, list) or isinstance(rules, dict)


@pytest.mark.parametrize("data", [
    # Edge: empty required fields
    {"Patient ID": "", "Provider ID": "", "Date": "2025-04-21", "Time": "15:00", "Diagnosis": "", "Type of service": ""},
    # Edge: invalid date
    {"Patient ID": "P001", "Provider ID": "D001", "Date": "2025-06-21", "Time": "0:00", "Diagnosis": "Z99", "Type of service": "Unknown"},
  ])
def test_evaluate_full_pipeline_edge_cases(data):
    try:
        result, _ = evaluate_full_pipeline(history_df_, data)
        assert "fraud_score" in result
    except Exception as e:
        pytest.fail(f"evaluate_full_pipeline crashed on edge case: {e}")

# pytest tests/