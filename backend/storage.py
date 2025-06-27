# storage.py
import os
import json
from datetime import datetime

FEEDBACK_DIR = "feedback_logs"
os.makedirs(FEEDBACK_DIR, exist_ok=True)

def store_feedback(claim, result, feedback):
    entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "feedback": feedback,
        "claim": claim,
        "result": result
    }
    filename = os.path.join(FEEDBACK_DIR, f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json")
    with open(filename, "w") as f:
        json.dump(entry, f, indent=2)
