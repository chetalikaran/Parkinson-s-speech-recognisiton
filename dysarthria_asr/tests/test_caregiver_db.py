import pytest

from dsr import caregiver_db as db


def test_caregiver_records_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "speechcare.sqlite3"))
    db.init_db()
    db.create_caregiver("a@example.com", "LongPassword!1")
    db.create_caregiver("b@example.com", "LongPassword!2")

    patient_a = db.create_patient("a@example.com", "Patient A", 60)
    patient_b = db.create_patient("b@example.com", "Patient B", 70)

    session_a = db.add_session("a@example.com", patient_a, "raw", "corrected", 0.2)
    db.save_correction("a@example.com", session_a, patient_a, "confirmed")

    assert [p["display_name"] for p in db.list_patients("a@example.com")] == ["Patient A"]
    assert [p["display_name"] for p in db.list_patients("b@example.com")] == ["Patient B"]
    assert db.list_sessions("a@example.com", patient_a)[0]["caregiver_correction"] == "confirmed"

    with pytest.raises(PermissionError):
        db.list_sessions("a@example.com", patient_b)


def test_password_is_not_stored_as_plaintext(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", str(tmp_path / "speechcare.sqlite3"))
    db.create_caregiver("c@example.com", "AnotherLongPass!2")
    assert db.authenticate("c@example.com", "AnotherLongPass!2")
    assert not db.authenticate("c@example.com", "incorrect")
    with db._connect() as conn:
        row = conn.execute("SELECT password_hash,salt FROM caregivers").fetchone()
    assert row["password_hash"] != "AnotherLongPass!2"
    assert len(row["salt"]) >= 32
