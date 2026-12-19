"""
src/db.py
SQLite database layer for Electricity Usage & Bill Forecaster.
Provides three functions:
  - init_db()          : Create DB file and table if not exist (idempotent)
  - insert_log(record) : Insert one prediction record
  - fetch_logs()       : Return all records as a pandas DataFrame
"""

import sqlite3
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _SRC_DIR.parent
DB_PATH = PROJECT_ROOT / "database" / "energy_logs.db"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS energy_logs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp            TEXT    NOT NULL,
    provider             TEXT    NOT NULL,
    phase                TEXT    NOT NULL,
    occupants            INTEGER NOT NULL,
    season               TEXT    NOT NULL,
    ac_hours             REAL    NOT NULL,
    fan_hours            REAL    NOT NULL,
    num_fridges          INTEGER NOT NULL DEFAULT 1,
    fridge_hours         REAL    NOT NULL DEFAULT 24.0,
    geyser_hours         REAL    NOT NULL,
    washing_hours        REAL    NOT NULL,
    predicted_kwh        REAL    NOT NULL,
    energy_charge_inr    REAL    NOT NULL,
    fppas_inr            REAL    NOT NULL,
    fixed_charge_inr     REAL    NOT NULL,
    electricity_duty_inr REAL    NOT NULL,
    total_bill_inr       REAL    NOT NULL
);
"""

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def init_db() -> None:
    """
    Create the database directory and energy_logs table if they don't exist.
    Safe to call multiple times (idempotent).
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(_CREATE_TABLE_SQL)
        conn.commit()


def insert_log(record: dict) -> None:
    """
    Insert one prediction record into energy_logs.

    Parameters
    ----------
    record : dict with keys matching all non-id columns of energy_logs.
             If 'timestamp' is missing, the current UTC time is used.
    """
    record = dict(record)  # don't mutate caller's dict
    if "timestamp" not in record or not record["timestamp"]:
        record["timestamp"] = datetime.now(timezone.utc).isoformat()

    sql = """
        INSERT INTO energy_logs (
            timestamp, provider, phase, occupants, season,
            ac_hours, fan_hours, num_fridges, fridge_hours,
            geyser_hours, washing_hours, predicted_kwh,
            energy_charge_inr, fppas_inr, fixed_charge_inr,
            electricity_duty_inr, total_bill_inr
        ) VALUES (
            :timestamp, :provider, :phase, :occupants, :season,
            :ac_hours, :fan_hours, :num_fridges, :fridge_hours,
            :geyser_hours, :washing_hours, :predicted_kwh,
            :energy_charge_inr, :fppas_inr, :fixed_charge_inr,
            :electricity_duty_inr, :total_bill_inr
        )
    """
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(sql, record)
        conn.commit()


def fetch_logs() -> pd.DataFrame:
    """
    Return all records from energy_logs, newest first.

    Returns
    -------
    pd.DataFrame — empty DataFrame (with correct columns) if no rows exist.
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DB_PATH.exists():
        init_db()

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM energy_logs ORDER BY timestamp DESC",
            conn,
        )
    return df


# ---------------------------------------------------------------------------
# Manual verification
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    init_db()
    print(f"Database initialised at: {DB_PATH}")

    dummy = {
        "provider": "Torrent Power",
        "phase": "1-Phase",
        "occupants": 3,
        "season": "Summer",
        "ac_hours": 6.0,
        "fan_hours": 8.0,
        "num_fridges": 1,
        "fridge_hours": 24.0,
        "geyser_hours": 0.0,
        "washing_hours": 1.0,
        "predicted_kwh": 285.0,
        "energy_charge_inr": 952.5,
        "fppas_inr": 712.5,
        "fixed_charge_inr": 25.0,
        "electricity_duty_inr": 253.5,
        "total_bill_inr": 1943.5,
    }
    insert_log(dummy)
    df = fetch_logs()
    print(f"Rows in DB: {len(df)}")
    print(df.tail(1).to_string())
