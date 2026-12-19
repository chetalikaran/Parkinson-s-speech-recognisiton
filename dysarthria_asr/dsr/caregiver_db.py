"""SQLite-backed caregiver accounts, patient profiles, and speech-session records.

Passwords are PBKDF2-HMAC-SHA256 hashes. Every patient/session query is scoped
by the authenticated caregiver email. Audio recordings are not persisted.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
from pathlib import Path
from typing import Optional

DB_PATH = os.environ.get(
    "SPEECHCARE_DB",
    str(Path(__file__).resolve().parents[1] / "data" / "speechcare.sqlite3")
)
ITERATIONS = 310_000


def _connect():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with _connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS caregivers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            caregiver_id INTEGER NOT NULL REFERENCES caregivers(id) ON DELETE CASCADE,
            display_name TEXT NOT NULL,
            age INTEGER,
            notes TEXT DEFAULT '',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            archived INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_patients_owner
            ON patients(caregiver_id, archived);
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            caregiver_id INTEGER NOT NULL REFERENCES caregivers(id) ON DELETE CASCADE,
            patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            raw_transcript TEXT NOT NULL DEFAULT '',
            corrected_transcript TEXT NOT NULL DEFAULT '',
            caregiver_correction TEXT NOT NULL DEFAULT '',
            severity_proxy REAL,
            status TEXT NOT NULL DEFAULT 'Recognised'
        );
        CREATE INDEX IF NOT EXISTS idx_sessions_owner_patient
            ON sessions(caregiver_id, patient_id, created_at DESC);
        """)
    try:
        os.chmod(DB_PATH, 0o600)
    except OSError:
        pass


def _derive(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)


def create_caregiver(email: str, password: str):
    init_db()
    email = (email or "").strip().lower()
    if not email or "@" not in email or len(email) > 254:
        raise ValueError("Enter a valid email address.")
    if len(password or "") < 10:
        raise ValueError("Password must contain at least 10 characters.")
    salt = secrets.token_bytes(16)
    digest = _derive(password, salt)
    try:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO caregivers(email,password_hash,salt) VALUES(?,?,?)",
                (email, digest.hex(), salt.hex())
            )
    except sqlite3.IntegrityError:
        raise ValueError("An account with this email already exists.")
    return email


def authenticate(email: str, password: str) -> bool:
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT password_hash,salt FROM caregivers WHERE email=? COLLATE NOCASE",
            ((email or "").strip(),)
        ).fetchone()
    if not row:
        # Perform a derivation to reduce account-enumeration timing differences.
        _derive(password or "", b"speechcare-fallback")
        return False
    actual = _derive(password or "", bytes.fromhex(row["salt"])).hex()
    return hmac.compare_digest(actual, row["password_hash"])


def _caregiver_id(email: str) -> int:
    with _connect() as conn:
        row = conn.execute(
            "SELECT id FROM caregivers WHERE email=? COLLATE NOCASE",
            ((email or "").strip(),)
        ).fetchone()
    if not row:
        raise PermissionError("Please sign in again.")
    return int(row["id"])


def create_patient(email: str, display_name: str, age: Optional[int], notes: str = "") -> int:
    owner = _caregiver_id(email)
    name = (display_name or "").strip()
    if not name:
        raise ValueError("Patient name is required.")
    if age is not None and not (1 <= int(age) <= 120):
        raise ValueError("Enter an age between 1 and 120.")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO patients(caregiver_id,display_name,age,notes) VALUES(?,?,?,?)",
            (owner, name, age, (notes or "").strip())
        )
        return int(cur.lastrowid)


def list_patients(email: str, include_archived: bool = False):
    owner = _caregiver_id(email)
    query = "SELECT id,display_name,age,notes,created_at,archived FROM patients WHERE caregiver_id=?"
    if not include_archived:
        query += " AND archived=0"
    query += " ORDER BY display_name COLLATE NOCASE"
    with _connect() as conn:
        return [dict(r) for r in conn.execute(query, (owner,)).fetchall()]


def get_patient(email: str, patient_id: int):
    owner = _caregiver_id(email)
    with _connect() as conn:
        row = conn.execute(
            "SELECT id,display_name,age,notes,created_at,archived FROM patients "
            "WHERE id=? AND caregiver_id=?",
            (int(patient_id), owner)
        ).fetchone()
    return dict(row) if row else None


def archive_patient(email: str, patient_id: int):
    owner = _caregiver_id(email)
    with _connect() as conn:
        cur = conn.execute(
            "UPDATE patients SET archived=1 WHERE id=? AND caregiver_id=?",
            (int(patient_id), owner)
        )
    if not cur.rowcount:
        raise PermissionError("Patient not found in your account.")


def add_session(email: str, patient_id: int, raw: str, corrected: str, severity):
    owner = _caregiver_id(email)
    with _connect() as conn:
        patient = conn.execute(
            "SELECT id FROM patients WHERE id=? AND caregiver_id=? AND archived=0",
            (int(patient_id), owner)
        ).fetchone()
        if not patient:
            raise PermissionError("Select a patient from your own account.")
        cur = conn.execute(
            """INSERT INTO sessions
            (caregiver_id,patient_id,raw_transcript,corrected_transcript,severity_proxy)
            VALUES(?,?,?,?,?)""",
            (owner, int(patient_id), raw or "", corrected or "", severity)
        )
        return int(cur.lastrowid)


def save_correction(email: str, session_id: int, patient_id: int, correction: str):
    owner = _caregiver_id(email)
    with _connect() as conn:
        cur = conn.execute(
            """UPDATE sessions SET caregiver_correction=?,status='Correction saved'
            WHERE id=? AND patient_id=? AND caregiver_id=?""",
            ((correction or "").strip(), int(session_id), int(patient_id), owner)
        )
    if not cur.rowcount:
        raise PermissionError("Session not found in this caregiver account.")


def list_sessions(email: str, patient_id: int, limit: int = 100):
    owner = _caregiver_id(email)
    if not get_patient(email, patient_id):
        raise PermissionError("Patient not found in your account.")
    with _connect() as conn:
        rows = conn.execute(
            """SELECT id,created_at,raw_transcript,corrected_transcript,
            caregiver_correction,severity_proxy,status
            FROM sessions WHERE caregiver_id=? AND patient_id=?
            ORDER BY created_at DESC LIMIT ?""",
            (owner, int(patient_id), int(limit))
        ).fetchall()
    return [dict(r) for r in rows]


def dashboard_counts(email: str):
    owner = _caregiver_id(email)
    with _connect() as conn:
        p = conn.execute(
            "SELECT COUNT(*) FROM patients WHERE caregiver_id=? AND archived=0",
            (owner,)
        ).fetchone()[0]
        s = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE caregiver_id=?",
            (owner,)
        ).fetchone()[0]
        c = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE caregiver_id=? AND caregiver_correction<>''",
            (owner,)
        ).fetchone()[0]
    return {"patients": p, "sessions": s, "corrections": c}
