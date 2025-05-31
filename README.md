# Healthcare Fraud Detection

## Overview

This PoC represents Tier 1 RBA logic only. Advanced fraud detection patterns and integrations (biometric, timestamp chaining, Tier 2) are part of protected IP not included in this demo.

When installed, the Fraud engine's fraud analysis is to be used to cross reference billing claims which are submitted later.

```
A simple script

def check_claim_against_dataset(claim_id, dataset_registry):

   # Matches a submitted claim against previously recorded real-time dataset using dataset_id.
   # Returns stored fraud score and rules if found.

   if claim_id in dataset_registry:
      return dataset_registry[claim_id] # return fraud score, rules, timestamp, etc.
   else:
      return {"error": "Claim not found in real-time dataset. FD system was not act}
```
---

## Developer Instructions

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/PongPingCheng/PoC.git
   cd PoC
   ```

2. **Install dependencies**:
   This project requires Python 3.8+ and the following packages:
   ```bash
   pip install -r requirements.txt
   ```

3. **Project Structure**:
   -  `data/`                         # Stores data to be neccessary for fraud detection. 
   -  `fraud_detection_result/ `      # Evaluation results (JSON/CSV from app).
   -  `synthetic_data/`               # Generated synthetic claim datasets.
   -  `app.py`                        # Streamlit web app for submitting and evaluating claims.
   -  `generate_output.py`            # Functions for evaluating claims and saving output files.
   -  `rule_engine.py`                # Fraud detection rules and evaluation functions.
   -  `historical_data_generator.py`  # Generates historical claim datasets for context.
   -  `data_set.py`                   # Contains predefined datasets like patient IDs, providers, services, flags, etc.
   -  `synthetic_data_generator.py`:  # Create valid and invalid datasets for all patterns of RBA
   -  `rules.yaml`:                   # Define fraud pattern
   


### Running the Generator

To generate synthetic data:

```bash
python synthetic_data_generator.py
```

This will:

- Generate historical claim data.
- Load fraud detection rules.
- For each rule in tier 1, generate synthetic claim samples.
- Evaluate claims against the rules.
- Save results in the `/synthetic_data/` folder as CSV.
- File naming convention: `{tier}.{category_name}.{rule_type}.{validity}.{csv}`
- Example: `Tier1.1.Ineligible_Beneficiaries.service_for_absent_not-present_patient_invalid.csv`
---

### Running the Streamlit app

1. Ensure you have the historical data generated at `data/record_claims.csv` (use your data generator scripts if needed).

2. Run the Streamlit app:
```bash
streamlit run app.py
```

3. Your browser will open the app UI, or open [http://localhost:8501](http://localhost:8501) manually.

4. Use the dropdowns to select synthetic claim data, submit the claim, and view fraud detection results.

5. Results are saved in `fraud_detection_result/` as JSON and CSV files.

### Notes
- The `data_set.py`  contains the necessary lists (`patient_ids`, `provider_ids`, `locations`, `diagnoses`, `services`, etc).
- The explanations for evidence_logs.csv, presence_logs.csv, telehealth_presence_logs.csv was contains in `data_set.py`.
- The app depends on the `rule_engine.py`, `rules.yaml` and `tier2_comparator.py` modules to perform fraud evaluations.
---
