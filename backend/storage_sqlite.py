# storage_sqlite.py

import sqlite3
from datetime import datetime
import json

DB_PATH = "fraud_detection_result/fraudshield.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS violations_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            provider_id TEXT,
            claim_data TEXT,
            result_data TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            provider_id TEXT,
            claim_data TEXT,
            result_data TEXT,
            feedback TEXT
        )
    """)

    conn.commit()
    conn.close()

init_db()

def store_violation(provider_id, claim_data, result_data):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO violations_log (timestamp, provider_id, claim_data, result_data)
        VALUES (?, ?, ?, ?)
    """, (
        datetime.utcnow().isoformat(),
        provider_id,
        json.dumps(claim_data),
        json.dumps(result_data)
    ))

    conn.commit()
    conn.close()

def store_feedback(provider_id, claim_data, result_data, feedback):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO feedback_log (timestamp, provider_id, claim_data, result_data, feedback)
        VALUES (?, ?, ?, ?, ?)
    """, (
        datetime.utcnow().isoformat(),
        provider_id,
        json.dumps(claim_data),
        json.dumps(result_data),
        feedback
    ))

    conn.commit()
    conn.close()
