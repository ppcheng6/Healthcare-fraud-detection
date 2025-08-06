
# 🏥 Healthcare Fraud Detection

## 📌 Overview

Fraud Shield is a full-stack prototype platform that detects healthcare fraud, waste, and abuse (FWA) using a combination of:
- 🧠 AI-based anomaly and fraud detection
- 📜 Rule-based Tier 1 & Tier 2 logic
- 🛠️ Hybrid scoring that merges model confidence with rule matches

It demonstrates a real-world fraud investigation workflow across multiple user roles (CP, Mid-Level, Expert) and includes:
- Real-time data analysis and evaluation
- Visual explanations of alerts
- Manual feedback and audit trails

### ✅ Key Features

🕵️‍♂️ Detect fraud, waste, and abuse in real-time
🤖 Combine AI fraud and anomaly detection with rule-based insights
🔍 Drill down into suspicious data with full transparency
🔒 Role-Based Access: CP, Mid-Level, and Expert dashboards
🗂️ Track actions and audits securely
📊 Use the sidebar to navigate between sections in dashbords

---

## 🛠️ Developer Instructions

### 1. Setup

Clone and enter the project directory:
```bash
git clone https://github.com/PongPingCheng/PoC.git
cd PoC
```

Create and activate a Python virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

Install Python dependencies:
```bash
pip install -r requirements.txt
```

> ✅ **Note:** Python 3.8+ is required.

---

### 2. Project Structure

```

├── app_pages/
│   ├── home.py                 # 🏠 Renders the landing page for Fraud Shield
│   ├── cp_dashboard.py         # 📂 Dashboard for Claim Processor (CP) level reviewers
│   │                           # Displays Tier 1 flagged claims and allows users to confirm or dismiss alerts. 
│   │                           # Logs decisions to the audit trail for accountability.
│   │                           # Integrates hybrid model results and allows deeper case validation.
│   │
│   ├── mid_level_dashboard.py  # 🔍Dashboard for Mid-Level reviewers to review T1 and T2 cases.
│   │                           # Provides My Queue, performance metrics, and escalation tools.
│   │                           # Integrates hybrid model results and allows deeper case validation.
│   │
│   ├── expert_dashboard.py     # 🧠 Admin/Expert dashboard for full case oversight.
│   │                           # Provides statistical summaries, anomaly detection, clustering, and heatmaps.
│   │                           # Enables advanced exploration of fraud patterns and case resolution.
│   │
│   ├── dashboard_utils.py      # 🧰 Utility functions shared across all dashboards
│   │                           # Includes case escalation, QA metrics, network graphs, 
│   │                           # CSV exports, and clustering logic.
│   │
├── backend/
│   ├── controllers/
│   │   ├── expert/
│   │   │   ├── ai_monitoring.py   # Detects extreme AI fraud scores
│   │   │   ├── audit_logs.py      # Displays a table of audit logs
│   │   │   ├── clusters.py        # Shows unique POS clusters
│   │   │   │                      # Renders referral network graph
│   │   │   │                      # Generates heatmap using static POS-to-location mapping
│   │   │   ├── high_impact.py     # filters and displays cases that exceed a specified 
│   │   │   │                      # fraud score threshold 
│   │   │   ├── qa_cp_oversight.py # Error categorization from CP review actions
│   │   │   │                      # Heatmap of error distribution across fraud types
│   │   │   │                      # Ranked table of fraud categories by CP error rate 
│   │   │   ├── review_dataset.py  # Allows selection by provider and record-level audit actions 
│   │   │   ├── system_overview.py # FWA detected (based on T1/T2 flags)
│   │   │   │                      # recovered from fraud-confirmed claims
│   │   │   │                      # Trend line of average fraud scores over time
│   │   │   ├── tier_analysis.py   # Render the T1 or T2 Tier Analysis section of the expert 
│   │   │   │                      # dashboard 
│   │   ├── mid/
│   │   │   ├── my_queue.py        # Filters the dataset to show only entries assigned to the 
│   │   │   │                      # logged-in user and displays their pending and completed review status.
│   │   │   ├── qa_cp_oversight.py # A heatmap of CP error distribution by fraud category
│   │   │   │                      # Ranked error rates for CPs based on their fraud labeling
│   │   │   ├── review_dataset.py  # Filters datasets by provider and fraud score
│   │   │   │                      # Displays detailed claim view
│   │   │   │                      # Enables decision-taking: Confirm Fraud / Mark Valid / Flag for Policy Review 
│   │   │   ├── t2_analysis.py     # A metric count of such cases
│   ├── ai_model.py             # ML/AI model inference
│   ├── auth.py                 # 🔐 Handles user authentication using SHA-256 password hashing
│   ├── data_set.py             # Lookup tables (IDs, locations, services, etc.)
│   ├── evaluate.py             # 🧪 Core pipeline to evaluate each dataset
│   │                           # 1. Rule engine
│   │                           # 2. Waste/abuse heuristics
│   │                           # 3. AI vectorized fraud models
│   │                           # 4. Hybrid (AI + rule agreement) fraud scoring
│   │                           
│   ├── historical_data_generator.py # 🧬 Generates synthetic historical claim data based on 
│   │                           # medical rules and heuristics.
│   │                           # Applies fraud detection pipeline to enrich records before storing in SQLite.
│   │                           # Used to bootstrap and refresh training or evaluation datasets.
│   ├── load_ai_models.py       # 🧠 Loads pretrained AI fraud detection models and their label encoders using 
│   │                            Joblib.
│   │                           # Models include checks for upcoding, lab abuse, kickbacks, identity theft, and more.
│   │
│   ├── load_historical_data.py # 🧾 Loads and validates historical and synthetic datasets from SQLite.
│   │                           # Ensures data integrity using SHA-256 hashes stored in .env metadata.
│   │                           # Refreshes timestamps to simulate live claim streaming.
│   │
│   ├── rule_engine.py          # 🧠 Applies custom rule-based logic defined in YAML files (rules.yaml,    
│   │                           # waste_abuse_rules.yaml).
│   │                           # Detects coding violations, scope issues, and overuse patterns.
│   │                           # Returns fraud pattern scores and textual alerts per claim.
│   │
│   ├── rules.yaml              # 📜 Contains fraud detection rules for CPT/ICD mismatch, POS violations, and 
│   │                           # provider-specific logic.
│   │                           # Parsed and applied by the rule engine during claim evaluation.
│   │
│   ├── storage_sqlite.py       # 💾 Handles storage and retrieval of audit logs and violations using SQLite.
│   │                           # Supports logging for user actions, model decisions, and reviewed outcomes.
│   │
│   ├── waste_abuse_rules.yaml  # 📜 Contains rules targeting wasteful or abusive claim behaviors
│   │                           # Used by the rule engine to score and flag such patterns.
├── components/
│   ├── result_display.py       # 📊 Formats and displays detailed fraud detection results.
│   │                           # Includes rule-based, hybrid, and AI model outputs.
│   │                           # Supports collapsible sections and provider-level context.
├── lib/                        # lib for Network Graph
├── models/                     # AI models
├── data/
│   ├── history_data.db        # 📚 Primary SQLite database for storing historical dataset.
│   ├── synthetic_dataset.db   # 🧬 dataset for valid and invalid
├── fraud_detection_result/
│   ├── fraudshield.db         # 🧾 Application metadata and logging database
├── .env                    # 🌐 Environment configuration file
│   │                       # Stores hash digests used for data integrity verification
│   │
├── app.py                  # 🚀 Main entry point for the Fraud Shield Streamlit application          
│   │                       # Handles page routing, user session management, and UI layout.
│   │                       # Loads historical and synthetic datasets after authentication.



```
### 3. Running the App

Start the application locally:
```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.


## 🏗️ System Architecture

Below is a high-level architecture diagram of **Fraud Shield**, illustrating how major components interact:

```
                +---------------------+
                |   Web Frontend UI   |
                |  (Streamlit Dashboards)
                +----------+----------+
                           |
                           v
                +---------------------+
                |   app.py (Router)   |
                +----------+----------+
                           |
      +--------------------+----------------------+
      |                                           |
      v                                           v
+-------------+                         +------------------+
| Dashboard   |                         |   Authentication |
| Pages (CP,  |                         |    (auth.py)     |
| Mid, Expert)|                         +------------------+
+-------------+
      |
      v
+------------------------+
|   dashboard_utils.py   |
+-----------+------------+
            |
            v
+------------------------+       +-----------------------+
|   backend/controllers  | <-->  |     components/       |
|  (expert, mid, cp)     |       |   result_display.py   |
+-----------+------------+       +-----------------------+
            |
            v
+------------------------+
|    evaluate.py         |
|    (Rule + AI scoring) |
+-----------+------------+
            |
   +--------+--------+
   |                 |
   v                 v
+-----------+   +-----------+
| ai_model  |   | rule_engine|
+-----------+   +-----------+
     |                 |
     v                 v
+-----------+   +----------------+
| models/   |   | rules.yaml     |
+-----------+   | waste_abuse... |
                +----------------+
              |
              v
      +----------------+
      | SQLite Storage |
      |  (audit logs,  |
      |  scores, data) |
      +----------------+
```

---


## 💡 Notes

- **Explanation UI**
  - Alerts are shown in collapsible sections categorized into:
    - 🚨 Fraud Alerts (e.g., upcoding, identity fraud)
    - ♻️ Waste Alerts (e.g., redundant labs, excess screenings)
    - ⚠️ Abuse Alerts (e.g., DME scams, kickbacks)
  - Each alert includes:
    - The triggered rule or AI model
    - The reason for the alert
    - Supporting dataset details and peer-provider comparisons

- **Waste and Abuse Detection**
  - Rule logic from `waste_abuse_rules.yaml` flags:
    - Excess frequency, service duplication, overuse patterns
  - AI models enhance detection by identifying subtle abuse trends
  - Final scores combine both systems for robust detection:
    - **Waste Score** = weighted AI + rule alert
    - **Abuse Score** = weighted AI + pattern violation

- **Feedback Logging**
  - User reviews are stored when marking dataset as “Correct” or “Incorrect”
  - Stored securely in SQLite via `fraudshield.db`:
    - `audit_Logs`: reviewer actions
    - `violations_log`: automated model/rule triggers

- **AI Fraud Detection Models**
  - AI anomoly detection models:
    - Kickback schemes
    - Overuse of services
    - Upcoding
    - Lab/test inflation
    - Unbundling and more
  - AI fraud detection models:
    - covid model
    - dme model
    - false claims model
    - grant research model
    - hospice home model
    - identity model
    - kickbacks model
    - lab testing model
    - money laundering model
    - other model
    - prescrition model
    - rpm telemdicine model
    - software claims model
    - upcoding model
