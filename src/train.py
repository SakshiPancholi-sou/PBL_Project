"""
src/train.py
Synthetic Data Generator & Random Forest Model Trainer
Run directly:  python src/train.py

Generates 2,000 realistic Gujarat household records with season-aware
appliance usage, computes monthly kWh from wattage × hours formulas,
trains a RandomForestRegressor, prints MAE and R², and saves:
  - data/synthetic_data.csv
  - models/energy_model.joblib
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _SRC_DIR.parent
DATA_PATH = PROJECT_ROOT / "data" / "synthetic_data.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "energy_model.joblib"

# ---------------------------------------------------------------------------
# Appliance wattages (Watts)
# ---------------------------------------------------------------------------
WATTAGES = {
    "ac":      1500,
    "fan":       75,
    "fridge":   150,   # always 24h/day
    "geyser":  2000,
    "washing":  500,
}
DAYS_PER_MONTH = 30

# ---------------------------------------------------------------------------
# Season definitions (month → season)
# ---------------------------------------------------------------------------
SEASONS = ["Summer", "Winter", "Monsoon"]

# Season-conditional hour distributions: (low, high) uniform range
# ac_hours, fan_hours, geyser_hours, washing_hours
SEASON_PROFILES = {
    #           ac          fan          geyser      washing
    "Summer":  ((2, 10),   (6, 14),     (0, 0.5),   (0.5, 2)),
    "Winter":  ((0, 1),    (2, 8),      (1, 3),     (0.5, 2)),
    "Monsoon": ((1, 5),    (4, 12),     (0, 1),     (0.5, 2)),
}

# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_data(n: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate n synthetic Gujarat household electricity consumption records.

    Returns a pd.DataFrame with columns:
        occupants, season, num_fridges,
        ac_hours, fan_hours, fridge_hours, geyser_hours, washing_hours,
        monthly_kwh
    """
    rng = np.random.default_rng(random_state)

    # Basic household attributes
    occupants = rng.integers(1, 7, size=n)                    # 1–6
    num_fridges = rng.choice([0, 1, 2], size=n, p=[0.1, 0.75, 0.15])
    seasons = rng.choice(SEASONS, size=n)

    ac_hours = np.zeros(n)
    fan_hours = np.zeros(n)
    geyser_hours = np.zeros(n)
    washing_hours = np.zeros(n)

    for i, season in enumerate(seasons):
        lo_ac, hi_ac = SEASON_PROFILES[season][0]
        lo_fan, hi_fan = SEASON_PROFILES[season][1]
        lo_gey, hi_gey = SEASON_PROFILES[season][2]
        lo_was, hi_was = SEASON_PROFILES[season][3]

        ac_hours[i] = rng.uniform(lo_ac, hi_ac)
        fan_hours[i] = rng.uniform(lo_fan, hi_fan) * min(occupants[i] / 2 + 1, 3)
        geyser_hours[i] = rng.uniform(lo_gey, hi_gey)
        washing_hours[i] = rng.uniform(lo_was, hi_was)

    fan_hours = np.clip(fan_hours, 0, 24)
    fridge_hours = np.full(n, 24.0)  # fridge always on

    # Monthly kWh = sum(watts × hours × 30 days) / 1000
    monthly_kwh = (
        WATTAGES["ac"]      * ac_hours      * DAYS_PER_MONTH +
        WATTAGES["fan"]     * fan_hours     * DAYS_PER_MONTH +
        WATTAGES["fridge"]  * fridge_hours  * DAYS_PER_MONTH * num_fridges +
        WATTAGES["geyser"]  * geyser_hours  * DAYS_PER_MONTH +
        WATTAGES["washing"] * washing_hours * DAYS_PER_MONTH
    ) / 1000.0

    # Add realistic Gaussian noise ±5%
    noise = rng.normal(0, monthly_kwh * 0.05)
    monthly_kwh = np.clip(monthly_kwh + noise, 10, None)

    df = pd.DataFrame({
        "occupants":     occupants,
        "season":        seasons,
        "num_fridges":   num_fridges,
        "ac_hours":      np.round(ac_hours, 2),
        "fan_hours":     np.round(fan_hours, 2),
        "fridge_hours":  fridge_hours,
        "geyser_hours":  np.round(geyser_hours, 2),
        "washing_hours": np.round(washing_hours, 2),
        "monthly_kwh":   np.round(monthly_kwh, 2),
    })
    return df


# ---------------------------------------------------------------------------
# Feature engineering (must mirror predictor.py)
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw DataFrame into the numeric feature matrix for the model.
    Season is one-hot encoded against a fixed category list.
    """
    df = df.copy()
    season_dummies = pd.get_dummies(df["season"], prefix="season")
    # Ensure all season columns are present (handles missing categories in small slices)
    for col in [f"season_{s}" for s in SEASONS]:
        if col not in season_dummies.columns:
            season_dummies[col] = 0

    season_dummies = season_dummies[[f"season_{s}" for s in SEASONS]]
    df = df.drop(columns=["season", "monthly_kwh"], errors="ignore")
    df = pd.concat([df, season_dummies], axis=1)
    return df


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------

def train(n: int = 2000) -> None:
    """Generate synthetic data, train model, save artefacts."""
    print("=== Electricity Forecaster — Model Training ===\n")

    # Ensure output directories exist
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Generate data
    print(f"Generating {n} synthetic records …")
    df = generate_data(n=n)
    df.to_csv(DATA_PATH, index=False)
    print(f"  Saved → {DATA_PATH}")
    print(f"  kWh range: {df['monthly_kwh'].min():.1f} – {df['monthly_kwh'].max():.1f}")
    print(f"  kWh mean : {df['monthly_kwh'].mean():.1f}\n")

    # 2. Build features
    X = build_features(df)
    y = df["monthly_kwh"]

    # 3. Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Train model
    print("Training RandomForestRegressor (100 trees) …")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # 5. Evaluate
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"  MAE : {mae:.2f} kWh")
    print(f"  R²  : {r2:.4f}\n")

    # 6. Save model
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")
    print("\nTraining complete.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train()
