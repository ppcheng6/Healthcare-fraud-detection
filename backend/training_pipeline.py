import os
import json
import argparse
import sqlite3
from datetime import datetime, UTC
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
import joblib
from sklearn.neighbors import NearestNeighbors

from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline

# -------------------------
# Model filenames expected by backend/load_ai_models.py
# -------------------------
try:
    from backend.load_ai_models import MODEL_CONFIG  # type: ignore
except Exception:
    MODEL_CONFIG: Dict[str, Tuple[str, str]] = {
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
        "phantom": ("rf_phantom.pkl", "label_phantom.pkl"),
    }

# Map dataset text -> model key
FRAUD_CATEGORY_TO_KEY: Dict[str, str] = {
    "Upcoding/Overbilling Fraud": "upcoding",
    "Lab Testing Fraud": "lab_testing",
    "DME Fraud": "dme",
    "Hospice/Home Health Fraud": "hospice_home",
    "False Claims Act Violation Fraud": "false_claims",
    "Grant/Research Fraud": "grant_research",
    "Kickbacks and Referral Fraud": "kickbacks",
    "Money Laundering/Wire Fraud": "money_laundering",
    "RPM/Telemedicine Fraud": "rpm_telemedicine",
    "Software/Claims System Fraud": "software_claims",
    "Prescription Fraud": "prescription",
    "Identity/Patient Fraud": "identity",
    "Phantom Billing/Unperformed Services Fraud": "phantom",
}

# Reverse map for robust lookup
KEY_TO_FRAUD_CATEGORY: Dict[str, str] = {v: k for k, v in FRAUD_CATEGORY_TO_KEY.items()}

# Columns never used as features at fit time (rule_engine also drops these)
DROP_AT_FIT = {"Patient ID", "Provider ID", "Date", "Time", "Fraud Label", "Fraud Category", "FraudType"}

META_VERSION = "1.4.0"  # fixes model_key→category mapping; CSV/SQLite auto-load; safer SMOTE; cleaner logs


# =======================
# Utilities
# =======================

def ensure_dir(p: str) -> str:
    """Create the directory if it doesn't exist and return the path."""
    os.makedirs(p, exist_ok=True)
    return p


def _prep_referral_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Match rule_engine.fraud_detection behavior:
    Convert 'Referral' into a binary 0/1 presence flag.
    """
    if "Referral" in df.columns:
        df = df.copy()
        df["Referral"] = np.where(df["Referral"].isna(), 0, 1).astype(int)
    return df


def build_encoders_fit_transform(df: pd.DataFrame, cat_cols: List[str]):
    """
    Fit LabelEncoders ONLY on the training set for each categorical column,
    and transform the training data to ordinal integers.

    Returns:
        (X_encoded: pd.DataFrame, encoders: dict[str, LabelEncoder])
    """
    df = df.copy()
    encoders: Dict[str, LabelEncoder] = {}

    for col in cat_cols:
        ser = df[col].astype(str).fillna("Unknown")
        uniq = pd.Index(ser.unique()).tolist()
        if "Unknown" not in uniq:
            uniq.append("Unknown")
        le = LabelEncoder()
        le.fit(uniq)
        encoders[col] = le
        # Robust transform with Unknown fallback
        df[col] = le.transform(ser.apply(lambda x: x if x in le.classes_ else "Unknown"))

    # Basic numeric cleanup (including bools)
    for col in df.columns:
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)
        if df[col].isna().any():
            if np.issubdtype(df[col].dtype, np.number):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(0)

    return df, encoders


def apply_encoders(df: pd.DataFrame, encoders: Dict[str, LabelEncoder]) -> pd.DataFrame:
    """Apply previously fit LabelEncoders to new data. Unseen labels → 'Unknown'."""
    df = df.copy()
    for col, le in encoders.items():
        if col in df.columns:
            ser = df[col].astype(str).fillna("Unknown").apply(lambda x: x if x in le.classes_ else "Unknown")
            df[col] = le.transform(ser)
    for col in df.columns:
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)
        if df[col].isna().any():
            if np.issubdtype(df[col].dtype, np.number):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(0)
    return df


def wrap_with_metadata(model, author: str) -> dict:
    """Wrap the trained model with metadata for versioning & provenance."""
    return {
        "model": model,
        "version": META_VERSION,
        "author": author,
        "saved_at": datetime.now(UTC).isoformat(),
    }


def clamp_k_neighbors(y_train: pd.Series, k: int) -> Optional[int]:
    """
    Ensure SMOTE/SMOTENC k_neighbors is feasible for the current
    minority class size: k <= n_minority-1 and >= 1.
    Return None to skip oversampling when not feasible.
    """
    counts = pd.Series(y_train).value_counts()
    if len(counts) < 2 or int(counts.min()) < 2:
        return None  # cannot oversample single-class or with minority<2
    n_min = int(counts.min())
    k_eff = min(k, max(1, n_min - 1))
    if k_eff < 1:
        return None
    return k_eff


def effective_sampling_strategy(y_train: pd.Series, requested: float) -> Optional[float]:
    """
    Ensure the SMOTE sampling_strategy (ratio) is feasible for the training split.

    - If single-class, return None (skip).
    - Clamp to at least current minority/majority ratio (plus a tiny epsilon).
    - Clamp to <= 1.0.
    """
    vc = pd.Series(y_train).value_counts()
    if len(vc) < 2:
        return None
    n_min, n_maj = int(vc.min()), int(vc.max())
    if n_min == 0:
        return None
    current = n_min / n_maj
    eps = 1e-6
    eff = max(requested, current + eps)
    eff = min(eff, 1.0)
    return eff if eff > 0 else None


def read_sql_table(db_path: str, table: str) -> pd.DataFrame:
    """Read the given SQLite table into a DataFrame."""
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table}", conn)


# Helper to coerce columns & decode POS for any loaded frame(s)
def _coerce_and_filter_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "POS" in df.columns:
        df = df.copy()
        df["POS"] = df["POS"].apply(decode_pos)

    needed = [
        "POS",
        "CPT_HCPCS",
        "CPT_HCPCS2",
        "CPT_HCPCS3",
        "Diagnosis",
        "Diagnosis2",
        "Diagnosis3",
        "Referral",
        "Device",
        "Service_Justification",
        "FraudType",
    ]
    missing = [c for c in ["FraudType"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    keep = [c for c in needed if c in df.columns]
    return df[keep]


# =======================
# Training
# =======================

def train_one(
    df_full: pd.DataFrame,
    model_key: str,
    fraud_category: str,
    out_dir: str,
    author: str,
    balancer: str,
    sampling_strategy: float,
    k_neighbors: int,
    test_size: float,
    random_state: int = 42,
    pre_split_train: Optional[pd.DataFrame] = None,
    pre_split_test: Optional[pd.DataFrame] = None,
):
    """
    Train a single binary classifier for a given fraud model bucket.

    Steps:
      1) Prepare features (incl. Referral flag) for the specific fraud category.
      2) Use provided pre-split train/test if available; otherwise perform a stratified split.
      3) Ordinal-encode categoricals with LabelEncoders (fit on train only).
      4) Balance with SMOTENC (ordinal) or SMOTE (after OneHot) per --balancer.
      5) Fit RandomForest; evaluate; persist model & encoders.

    Returns: summary dict
    """
    model_file, label_file = MODEL_CONFIG[model_key]

    # Keep only this category; skip if no rows
    df_full = _prep_referral_flag(df_full)

    df = df_full[(df_full["FraudType"] == fraud_category) | (df_full["FraudType"] == "Valid")]
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    if df.empty:
        return {
            "model_key": model_key,
            "model_path": None,
            "labels_path": None,
            "n_train": 0,
            "n_test": 0,
            "report": {},
            "metrics": {},
            "features": [],
            "balancer": {"applied": False, "mode": balancer, "reason": "no_rows"},
            "skipped": True,
        }

    TARGET = "FraudType"
    feature_cols = [c for c in df.columns if c not in DROP_AT_FIT | {TARGET}]
    y_all = df[TARGET].astype(str)

    # Build train/test subsets
    if (pre_split_train is not None) and (pre_split_test is not None):
        tr = pre_split_train[(pre_split_train[TARGET] == fraud_category) | (pre_split_train[TARGET] == "Valid")].copy()
        tr = tr.sample(frac=1, random_state=42).reset_index(drop=True)

        te = pre_split_test[(pre_split_test[TARGET] == fraud_category) | (pre_split_test[TARGET] == "Valid")].copy()

        if tr.empty or te.empty:
            return {
                "model_key": model_key,
                "model_path": None,
                "labels_path": None,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "report": {},
                "metrics": {},
                "features": [],
                "balancer": {"applied": False, "mode": balancer, "reason": "empty_split_subset"},
                "skipped": True,
            }

        # Align columns to expected features
        tr = tr.reindex(columns=df.columns, fill_value=np.nan)
        te = te.reindex(columns=df.columns, fill_value=np.nan)

        X_tr_raw, y_tr = tr[feature_cols].copy(), tr[TARGET].astype(str)
        X_te_raw, y_te = te[feature_cols].copy(), te[TARGET].astype(str)
    else:
        X_raw = df[feature_cols].copy()
        y = y_all
        try:
            X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
                X_raw, y, test_size=test_size, random_state=random_state, stratify=y
            )
        except ValueError:
            # Fallback for tiny classes
            X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
                X_raw, y, test_size=test_size, random_state=random_state, stratify=None
            )

    # Categorical columns (raw dtype check) – use train columns for stability
    cat_cols = [c for c in X_tr_raw.columns if (X_tr_raw[c].dtype == "object" or str(X_tr_raw[c].dtype) == "category")]

    # Fit encoders on TRAIN ONLY (ordinal ints)
    X_tr_enc, encoders = build_encoders_fit_transform(X_tr_raw, cat_cols)
    X_te_enc = apply_encoders(X_te_raw, encoders)

    # Learner
    clf = RandomForestClassifier(n_estimators=10, random_state=random_state, n_jobs=-1)

    smote_info = {
        "applied": False,
        "strategy": None,
        "k_neighbors": None,
        "before": pd.Series(y_tr).value_counts().to_dict(),
        "after": None,
        "mode": balancer,
    }

    # Decide effective sampling ratio & neighbors
    eff_ratio = effective_sampling_strategy(y_tr, sampling_strategy)
    k_eff = clamp_k_neighbors(y_tr, k_neighbors)
    if eff_ratio is not None and eff_ratio > sampling_strategy + 1e-9:
        print(f"[SMOTE] Requested ratio {sampling_strategy} too small for current split; using {eff_ratio:.6f}.")

    if balancer == "smotenc":
        # SMOTE-NC on ordinal-encoded features
        if k_eff is not None and eff_ratio is not None:
            cat_idx = [X_tr_enc.columns.get_loc(c) for c in cat_cols if c in X_tr_enc.columns]
            try:
                neighbors = NearestNeighbors(n_neighbors=k_eff, n_jobs=-1)
                smote = SMOTENC(
                    categorical_features=cat_idx,
                    sampling_strategy=eff_ratio,
                    k_neighbors=neighbors,
                    random_state=random_state,
                )
                X_res, y_res = smote.fit_resample(X_tr_enc, y_tr)
                clf.fit(X_res, y_res)
                smote_info.update({
                    "applied": True,
                    "strategy": float(eff_ratio),
                    "k_neighbors": int(k_eff),
                    "after": pd.Series(y_res).value_counts().to_dict(),
                })
            except Exception as e:
                print(f"[SMOTENC] Falling back without oversampling: {e}")
                clf.fit(X_tr_enc, y_tr)
        else:
            clf.fit(X_tr_enc, y_tr)

        # Evaluate
        y_pred = clf.predict(X_te_enc)

        # Persist model + encoders
        model_obj = wrap_with_metadata(clf, author)
        labels_obj = encoders

    else:  # balancer == "smote"  (after OneHot)
        # Build OneHot over the ordinal-coded categoricals
        cat_categories = [np.arange(len(encoders[c].classes_)) for c in cat_cols]
        pre = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(categories=cat_categories, handle_unknown="ignore"), cat_cols),
            ],
            remainder="passthrough",
        )

        if k_eff is not None and eff_ratio is not None:
            try:
                neighbors = NearestNeighbors(n_neighbors=k_eff, n_jobs=-1)
                imb = ImbPipeline(
                    steps=[
                        ("pre", pre),
                        ("smote", SMOTE(sampling_strategy=eff_ratio, k_neighbors=neighbors, random_state=random_state)),
                        ("clf", clf),
                    ]
                )
                imb.fit(X_tr_enc, y_tr)
                smote_info.update({
                    "applied": True,
                    "strategy": float(eff_ratio),
                    "k_neighbors": int(k_eff),
                })
            except Exception as e:
                print(f"[SMOTE] Falling back without oversampling: {e}")
                imb = SkPipeline(steps=[("pre", pre), ("clf", clf)])
                imb.fit(X_tr_enc, y_tr)
        else:
            imb = SkPipeline(steps=[("pre", pre), ("clf", clf)])
            imb.fit(X_tr_enc, y_tr)

        y_pred = imb.predict(X_te_enc)

        # Save the full pipeline as the model (expects ordinal ints; rule_engine still applies LabelEncoders)
        model_obj = wrap_with_metadata(imb, author)
        labels_obj = encoders  # dict of LabelEncoders for rule_engine

    # ---- Report & Metrics (Precision/Recall/F1) ----
    report = classification_report(y_te, y_pred, output_dict=True, zero_division=0)
    acc = float(report.get("accuracy", 0.0))

    def _metric(d, k):
        return round(float(d.get(k, 0.0)), 4)

    invalid = report.get(fraud_category, {})
    valid = report.get("Valid", {})
    macro = report.get("macro avg", {})
    weighted = report.get("weighted avg", {})

    metrics = {
        # per-class
        "precision_Invalid": _metric(invalid, "precision"),
        "recall_Invalid": _metric(invalid, "recall"),
        "f1_Invalid": _metric(invalid, "f1-score"),
        "precision_Valid": _metric(valid, "precision"),
        "recall_Valid": _metric(valid, "recall"),
        "f1_Valid": _metric(valid, "f1-score"),
        # averages
        "precision_macro": _metric(macro, "precision"),
        "recall_macro": _metric(macro, "recall"),
        "f1_macro": _metric(macro, "f1-score"),
        "precision_weighted": _metric(weighted, "precision"),
        "recall_weighted": _metric(weighted, "recall"),
        "f1_weighted": _metric(weighted, "f1-score"),
        # overall
        "accuracy": round(acc, 4),
    }

    print(
        f"→ [{model_key}] {fraud_category}\n"
        f"  Accuracy: {metrics['accuracy']:.4f}\n"
        f"  Macro Precision: {metrics['precision_macro']:.4f}, Macro Recall: {metrics['recall_macro']:.4f}\n"
        f"  Invalid -> Precision: {metrics['precision_Invalid']:.4f}, Recall: {metrics['recall_Invalid']:.4f}\n"
        f"  Valid   -> Precision: {metrics['precision_Valid']:.4f}, Recall: {metrics['recall_Valid']:.4f}\n"
    )

    # Persist artifacts
    ensure_dir(out_dir)
    model_path = os.path.join(out_dir, model_file)
    labels_path = os.path.join(out_dir, label_file)
    joblib.dump(model_obj, model_path, compress=3)
    joblib.dump(labels_obj, labels_path, compress=3)

    return {
        "model_key": model_key,
        "model_path": model_path,
        "labels_path": labels_path,
        "n_train": int(len(X_tr_enc)),
        "n_test": int(len(X_te_enc)),
        "report": report,
        "metrics": metrics,
        "features": X_tr_enc.columns.tolist(),
        "balancer": smote_info,
        "skipped": False,
    }


def decode_pos(val):
    """Decodes POS (Place of Service) from bytes to int if needed."""
    if isinstance(val, bytes):
        return int.from_bytes(val, byteorder="little")
    try:
        return int(val)
    except Exception:
        return val


def _load_dataframe(csv_path: Optional[str], sqlite_path: Optional[str], table: Optional[str]) -> pd.DataFrame:
    """Load data from CSV or SQLite. CSV takes precedence if provided."""
    if csv_path:
        df = pd.read_csv(csv_path)
    elif sqlite_path and table:
        df = read_sql_table(sqlite_path, table)
    else:
        raise ValueError("Provide either --csv or both --sqlite and --table.")

    df = _coerce_and_filter_columns(df)
    return df


def main():
    """
    Entry point:
      - Parse CLI args
      - Load table from CSV or SQLite OR use pre-split CSVs
      - Train all configured model buckets
      - Print per-model accuracy to console
      - Save a combined JSON report
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--sqlite", default=None, help="Path to SQLite DB (optional)")
    ap.add_argument("--table", default=None, help="SQLite table name (required if --sqlite)")
    ap.add_argument("--train_csv", default="data/train_data.csv", help="Path to pre-split training CSV (optional)")
    ap.add_argument("--test_csv", default="data/test_data.csv", help="Path to pre-split testing CSV (optional)")
    ap.add_argument("--models_dir", default="models")
    ap.add_argument("--reports_dir", default="models/reports")
    ap.add_argument("--author", default="unknown")
    ap.add_argument(
        "--balancer", choices=["smote", "smotenc"], default="smote",
        help="Use SMOTE (after OneHot) or SMOTENC (Ordinal + cat indices).",
    )
    ap.add_argument(
        "--sampling_strategy", type=float, default=1.0,
        help="Target minority/majority ratio (e.g., 0.5). 1.0 balances to parity.",
    )
    ap.add_argument("--k_neighbors", type=int, default=5, help="k for SMOTE/SMOTENC.")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    # Load data (pre-split if provided)
    if args.train_csv and args.test_csv:
        train_df = _coerce_and_filter_columns(pd.read_csv(args.train_csv))
        test_df = _coerce_and_filter_columns(pd.read_csv(args.test_csv))
        df = pd.concat([train_df, test_df], ignore_index=True)  # for column alignment / filtering logic
        source_kind = "pre_split_csv"
        print(f"Using pre-split CSVs:\n  train: {os.path.abspath(args.train_csv)}\n  test:  {os.path.abspath(args.test_csv)}")
    else:
        df = _load_dataframe(csv_path=args.csv, sqlite_path=args.sqlite, table=args.table)
        train_df = None
        test_df = None
        source_kind = "csv" if args.csv else "sqlite"

    ensure_dir(args.models_dir)
    ensure_dir(args.reports_dir)

    print(
        f"Training with balancer='{args.balancer}', sampling_strategy={args.sampling_strategy}, "
        f"k_neighbors={args.k_neighbors}, test_size={args.test_size}"
    )

    summary = []

    # === Use the correct category for each model_key ===
    for model_key in MODEL_CONFIG.keys():
        fraud_category = KEY_TO_FRAUD_CATEGORY.get(model_key)
        if fraud_category is None:
            print(f"[WARN] No fraud category mapped for model_key='{model_key}'. Skipping.")
            continue

        info = train_one(
            df_full=df,
            model_key=model_key,
            fraud_category=fraud_category,
            out_dir=args.models_dir,
            author=args.author,
            balancer=args.balancer,
            sampling_strategy=args.sampling_strategy,
            k_neighbors=args.k_neighbors,
            test_size=args.test_size,
            random_state=args.random_state,
            pre_split_train=train_df,
            pre_split_test=test_df,
        )

        if info.get("skipped"):
            print(f"[SUMMARY] {model_key:22s}  skipped (no rows)")
            continue

        m = info["metrics"]
        print(
            f"[SUMMARY] {model_key:22s}  "
            f"acc={m.get('accuracy', 0.0):.4f}  "
            f"F1w={m.get('f1_weighted', 0.0):.4f}  "
            f"F1m={m.get('f1_macro', 0.0):.4f}"
        )

        summary.append(
            {
                "model_key": info["model_key"],
                "fraud_category": fraud_category,
                "model_path": info["model_path"],
                "labels_path": info["labels_path"],
                "n_train": info["n_train"],
                "n_test": info["n_test"],
                # per-class
                "precision_Invalid": m["precision_Invalid"],
                "recall_Invalid": m["recall_Invalid"],
                "f1_Invalid": m["f1_Invalid"],
                "precision_Valid": m["precision_Valid"],
                "recall_Valid": m["recall_Valid"],
                "f1_Valid": m["f1_Valid"],
                # averages
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "f1_macro": m["f1_macro"],
                "precision_weighted": m["precision_weighted"],
                "recall_weighted": m["recall_weighted"],
                "f1_weighted": m["f1_weighted"],
                # overall
                "accuracy": m["accuracy"],
                "balancer": info["balancer"],
            }
        )

    report_path = os.path.join(
        args.reports_dir, f"training_report_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "source": source_kind,
                "csv": os.path.abspath(args.csv) if args.csv else None,
                "train_csv": os.path.abspath(args.train_csv) if args.train_csv else None,
                "test_csv": os.path.abspath(args.test_csv) if args.test_csv else None,
                "sqlite": os.path.abspath(args.sqlite) if args.sqlite else None,
                "table": args.table,
                "rows": int(len(df)),
                "author": args.author,
                "balancer": args.balancer,
                "summary": summary,
            },
            f,
            indent=2,
        )

    print(f"✅ Training complete. Report -> {report_path}")


def decode_pos(val):
    """Decodes POS (Place of Service) from bytes to int if needed."""
    if isinstance(val, bytes):
        return int.from_bytes(val, byteorder="little")
    try:
        return int(val)
    except Exception:
        return val


if __name__ == "__main__":
    main()
