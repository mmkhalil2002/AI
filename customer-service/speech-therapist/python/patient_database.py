"""Store patient records for a single clinic in SQLite."""

from contextlib import closing, contextmanager
import json
import re
import sqlite3
from pathlib import Path

from dotenv import dotenv_values


def configured_business_id():
    common = Path(__file__).resolve().parents[1] / "config" / ".env-common"
    return dotenv_values(common, encoding="utf-8-sig").get("BUISNESS_ID") or ""


def validate_client_id(client_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", client_id):
        raise RuntimeError("Set a valid BUISNESS_ID in config/.env-common.")


@contextmanager
def _transaction(path):
    with closing(sqlite3.connect(path, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA secure_delete = ON")
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        yield db


def initialize_patient_database(path, client_id):
    validate_client_id(client_id)
    legacy = path.with_name("customers.json")
    with _transaction(path) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS clinic_identity (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                client_id TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                customer_key TEXT PRIMARY KEY, details TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS appointments (
                id TEXT PRIMARY KEY,
                provider_id TEXT NOT NULL,
                starts_at REAL NOT NULL,
                ends_at REAL NOT NULL CHECK (ends_at > starts_at),
                phone TEXT NOT NULL,
                dob TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                cancelled INTEGER NOT NULL DEFAULT 0,
                customer_key TEXT NOT NULL REFERENCES customers(customer_key)
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS schedule_by_provider
            ON appointments (provider_id, starts_at, ends_at) WHERE cancelled = 0
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS schedule_by_patient
            ON appointments (provider_id, phone, dob, starts_at, id) WHERE cancelled = 0
        """)
        owner = db.execute("SELECT client_id FROM clinic_identity WHERE id = 1").fetchone()
        if owner is None and legacy.exists():
            records = json.loads(legacy.read_text(encoding="utf-8-sig"))
            if not isinstance(records, dict):
                raise RuntimeError("The legacy customer file is not a valid customer map.")
            db.executemany(
                "INSERT INTO customers (customer_key, details) VALUES (?, ?)",
                ((key, json.dumps(details, ensure_ascii=False))
                 for key, details in normalize_legacy_customers(records).items()),
            )
        if owner is not None and owner["client_id"] != client_id:
            db.execute("DELETE FROM appointments")
            db.execute("DELETE FROM customers")
        columns = {row["name"] for row in db.execute("PRAGMA table_info(appointments)")}
        if "customer_key" not in columns:
            db.execute("ALTER TABLE appointments ADD COLUMN customer_key TEXT REFERENCES customers(customer_key)")
        for appointment in db.execute("SELECT id, phone, dob FROM appointments WHERE customer_key IS NULL"):
            key = link_customer(db, appointment["phone"], appointment["dob"])
            db.execute("UPDATE appointments SET customer_key = ? WHERE id = ?", (key, appointment["id"]))
        db.execute("CREATE INDEX IF NOT EXISTS appointments_by_customer ON appointments (customer_key, starts_at)")
        db.execute("INSERT OR REPLACE INTO clinic_identity VALUES (1, ?)", (client_id,))

    # Remove the old format only after SQLite has committed. On retry the
    # stored clinic ID prevents the legacy records from being imported again.
    legacy.unlink(missing_ok=True)
    legacy.with_suffix(".json.tmp").unlink(missing_ok=True)


def normalize_legacy_customers(records):
    normalized = dict(records)
    for key, details in records.items():
        if not isinstance(details, dict):
            continue
        phone = str(details.get("phone_e164") or key.partition("|")[0]).strip()
        if not re.fullmatch(r"\+[0-9]{6,15}", phone):
            continue
        dob = str(details.get("dob") or key.partition("|")[2]).strip()
        canonical = f"{phone}|{dob}"
        if canonical != key and canonical in normalized:
            continue
        normalized.pop(key)
        normalized[canonical] = dict(details, phone_e164=phone, dob=dob)
    return normalized


def link_customer(db, phone, dob):
    phone_e164 = "+" + "".join(re.findall(r"[0-9]", phone))
    key = f"{phone_e164}|{dob.strip()}"
    details = {"phone_e164": phone_e164, "dob": dob, "appointment_only": True}
    db.execute("INSERT OR IGNORE INTO customers VALUES (?, ?)", (key, json.dumps(details)))
    return key


@contextmanager
def patient_connection(path, client_id):
    with _transaction(path) as db:
        owner = db.execute("SELECT client_id FROM clinic_identity WHERE id = 1").fetchone()
        if owner is None or owner["client_id"] != client_id:
            raise RuntimeError("The patient database belongs to a different clinic.")
        yield db
