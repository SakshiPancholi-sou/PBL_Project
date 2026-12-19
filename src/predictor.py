"""
src/predictor.py
ML Inference Helper — wraps the saved Random Forest model.

Usage:
    from src.predictor import predict_kwh

    kwh = predict_kwh({
        "occupants": 4,
        "season": "Summer",
        "num_fridges": 1,
        "ac_hours": 6.0,
        "fan_hours": 8.0,
        "geyser_hours": 0.0,
        "washing_hours": 1.0,
    })
"""

from pathlib import Path

import joblib
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & constants (must stay in sync with src/train.py)
# ---------------------------------------------------------------------------
_SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _SRC_DIR.parent
MODEL_PATH = PROJECT_ROOT / "models" / "energy_model.joblib"

# Season categories — same order as used in training (build_features)
SEASONS = ["Summer", "Winter", "Monsoon"]

# Fridge always runs 24h/day (hardcoded per design decision #2)
FRIDGE_HOURS_ALWAYS_ON = 24.0

# ---------------------------------------------------------------------------
# Lazy model loader (cached at module level)
# ---------------------------------------------------------------------------
_model = None


def _load_model():
    """Load the model from disk once; return cached reference thereafter."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found at '{MODEL_PATH}'.\n"
                "Run  python src/train.py  to generate it first."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict_kwh(inputs: dict) -> float:
    """
    Predict monthly electricity consumption (kWh) from appliance usage inputs.

    Parameters
    ----------
    inputs : dict with keys:
        occupants     (int)   1–6
        season        (str)   "Summer" | "Winter" | "Monsoon"
        num_fridges   (int)   0, 1, or 2
        ac_hours      (float) daily AC usage hours
        fan_hours     (float) daily fan usage hours
        geyser_hours  (float) daily geyser usage hours
        washing_hours (float) daily washing machine usage hours

    Returns
    -------
    float — predicted monthly kWh, rounded to 2 decimal places
    """
    model = _load_model()

    row = {
        "occupants":     float(inputs["occupants"]),
        "num_fridges":   float(inputs.get("num_fridges", 1)),
        "ac_hours":      float(inputs["ac_hours"]),
        "fan_hours":     float(inputs["fan_hours"]),
        "fridge_hours":  FRIDGE_HOURS_ALWAYS_ON,
        "geyser_hours":  float(inputs["geyser_hours"]),
        "washing_hours": float(inputs["washing_hours"]),
    }

    df = pd.DataFrame([row])

    # One-hot encode season — must match training column order exactly
    season_val = str(inputs.get("season", "Summer"))
    for s in SEASONS:
        df[f"season_{s}"] = 1.0 if season_val == s else 0.0

    # Column order must match build_features() in train.py
    feature_cols = (
        ["occupants", "num_fridges", "ac_hours", "fan_hours",
         "fridge_hours", "geyser_hours", "washing_hours"]
        + [f"season_{s}" for s in SEASONS]
    )
    df = df[feature_cols]

    result = model.predict(df)
    return round(float(result[0]), 2)


# ---------------------------------------------------------------------------
# Manual verification
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_inputs = [
        {"occupants": 2, "season": "Winter", "num_fridges": 1,
         "ac_hours": 0, "fan_hours": 4, "geyser_hours": 2, "washing_hours": 1},
        {"occupants": 5, "season": "Summer", "num_fridges": 2,
         "ac_hours": 8, "fan_hours": 12, "geyser_hours": 0, "washing_hours": 1.5},
        {"occupants": 3, "season": "Monsoon", "num_fridges": 1,
         "ac_hours": 3, "fan_hours": 8, "geyser_hours": 0.5, "washing_hours": 1},
    ]
    for inp in test_inputs:
        kwh = predict_kwh(inp)
        print(f"Season={inp['season']:8s} | AC={inp['ac_hours']}h | "
              f"Fridges={inp['num_fridges']} | Predicted: {kwh} kWh/month")
