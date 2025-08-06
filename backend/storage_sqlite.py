import sqlite3
from datetime import datetime
import json
import bcrypt
from typing import List, Dict

DB_PATH = "fraud_detection_result/fraudshield.db"

# ================================
# 🛠️ USER TABLE MANAGEMENT
# ================================

def init_user_table():
    """
    Creates the 'users' table in the SQLite database if it does not already exist.
    
    Table schema:
        - id (int, primary key)
        - username (text, unique)
        - password_hash (text)
    
    Returns:
        None
    """

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
        """)
        conn.commit()

def create_user(username: str, password: str):
    """
    Creates a new user with a securely hashed password and inserts it into the 'users' table.
    
    Args:
        username (str): The unique username.
        password (str): The plaintext password to be hashed.
    
    Returns:
        None
    
    Notes:
        - Prevents duplicate users with UNIQUE constraint.
        - Prints success or warning to console.
    """

    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt())

    try:
        with sqlite3.connect(DB_PATH) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO users (username, password_hash)
                VALUES (?, ?)
            """, (username, hashed))
            conn.commit()
            print(f"✅ User '{username}' created.")
    except sqlite3.IntegrityError:
        print(f"⚠️ User '{username}' already exists.")

def verify_user(username: str, password: str) -> bool:
    """
    Verifies the given username and password against the stored hash in the database.
    
    Args:
        username (str): Username to authenticate.
        password (str): Plaintext password entered by user.
    
    Returns:
        bool: True if credentials match, False otherwise.
    """

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT password_hash FROM users WHERE username = ?", (username,))
        result = cursor.fetchone()
        if result:
            return bcrypt.checkpw(password.encode(), result[0])
    return False

# ================================
# 🧾 DATABASE INIT
# ================================

def init_db():
    """
    Initializes the database schema by creating the following tables if they don't exist:
        - violations_log
        - audit_logs
    
    Each table tracks timestamps, provider/user IDs, JSON-encoded data, and relevant metadata.
    
    Returns:
        None
    """

    with sqlite3.connect(DB_PATH) as conn:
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
            CREATE TABLE IF NOT EXISTS audit_logs (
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

# Call on import to ensure DB schema exists
init_db()

# ================================
# 🚨 VIOLATION STORAGE
# ================================

def store_violation(provider_id: str, dataset: dict, result_data: dict):
    """
    Logs a violation entry to the `violations_log` table.
    
    Args:
        provider_id (str): ID of the provider associated with the violation.
        dataset (dict): Contextual data related to the violation.
        result_data (dict): Result or output of the fraud detection logic.
    
    Returns:
        None
    """

    with sqlite3.connect(DB_PATH) as conn:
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

# ================================
# 📜 AUDIT STORAGE & RETRIEVAL
# ================================

def store_Audit(user: str, provider_id: str, dataset: dict, result_data: dict, action: str):
    """
    Stores an audit event, typically triggered by a user action, into the `audit_logs` table.
    
    Args:
        user (str): Username of the actor.
        provider_id (str): ID of the affected provider.
        dataset (dict): Data that was reviewed or modified.
        result_data (dict): Resulting outcome from the audit or action.
        action (str): Description of the action taken.
    
    Returns:
        None
    """

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO audit_logs (user, timestamp, provider_id, dataset, result_data, action)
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

def load_Audit() -> List[Dict]:
    """
    Fetches all audit log records and returns them as a list of dictionaries.
    
    Returns:
        List[Dict]: Parsed list of audit entries, each containing:
            - id, user, timestamp, provider_id, dataset, result_data, action
    """

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, user, timestamp, provider_id, dataset, result_data, action
            FROM audit_logs
        """)
        rows = cursor.fetchall()

    logs = []
    for row in rows:
        logs.append({
            'id': row[0],
            'user': row[1],
            'timestamp': row[2],
            'provider_id': row[3],
            'dataset': json.loads(row[4]),
            'result_data': json.loads(row[5]),
            'action': row[6]
        })
    return logs
