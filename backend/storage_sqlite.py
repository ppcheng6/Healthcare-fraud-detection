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
            dataset TEXT,
            result_data TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS audit_Logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT,
            timestamp TEXT,
            provider_id TEXT,
            dataset TEXT,
            result_data TEXT,
            action TEXT
        )
    """)

    conn.commit()
    conn.close()

init_db()

def store_violation(provider_id, dataset, result_data):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO violations_log (timestamp, provider_id, dataset, result_data)
        VALUES (?, ?, ?, ?)
    """, (
        datetime.utcnow().isoformat(),
        provider_id,
        json.dumps(dataset),
        json.dumps(result_data)
    ))

    conn.commit()
    conn.close()

def store_Audit(user, provider_id, dataset, result_data, action):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO audit_Logs (user, timestamp, provider_id, dataset, result_data, action)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        user,
        datetime.utcnow().isoformat(),
        provider_id,
        json.dumps(dataset),
        json.dumps(result_data),
        action
    ))

    conn.commit()
    conn.close()
    
def load_Audit():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, user, timestamp, provider_id, dataset, result_data, action
        FROM Audit_Logs
    """)

    rows = cursor.fetchall()
    conn.close()

    # Optionally, parse JSON fields back to Python objects
    audit_logs = []
    for row in rows:
        audit_logs.append({
            'id': row[0],
            'user': row[1],
            'timestamp': row[2],
            'provider_id': row[3],
            'dataset': json.loads(row[4]),
            'result_data': json.loads(row[5]),
            'action': row[6],
        })

    return audit_logs
