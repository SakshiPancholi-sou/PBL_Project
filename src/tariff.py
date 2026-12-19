"""
src/tariff.py
Gujarat Electricity Tariff Engine — Telescopic Slab Billing
Supports:
  - Torrent Power (Ahmedabad RGP)
  - UGVCL (Urban RGPU)
"""

# ---------------------------------------------------------------------------
# Tariff Constants
# ---------------------------------------------------------------------------

# Torrent Power — Ahmedabad RGP
TORRENT_SLABS = [
    (50,  3.20),   # 0–50 units  @ ₹3.20
    (150, 3.95),   # 51–200 units @ ₹3.95  (150 units wide)
    (None, 5.00),  # > 200 units  @ ₹5.00
]
TORRENT_FIXED = {
    "1-Phase": 25.0,
    "3-Phase": 65.0,
}

# UGVCL — Urban RGPU
UGVCL_SLABS = [
    (50,  3.05),   # 0–50 units    @ ₹3.05
    (50,  3.50),   # 51–100 units  @ ₹3.50  (50 units wide)
    (150, 4.15),   # 101–250 units @ ₹4.15  (150 units wide)
    (None, 5.20),  # > 250 units   @ ₹5.20
]
# UGVCL fixed charge: ₹15 per sanctioned kW
UGVCL_FIXED_PER_KW = 15.0

# Common surcharges
FPPAS_RATE = 2.50          # ₹ per unit (Fuel & Power Purchase Adjustment Surcharge)
ELECTRICITY_DUTY_RATE = 0.15  # 15% Government Electricity Duty


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _telescopic_energy_charge(kwh: float, slabs: list) -> float:
    """
    Calculate energy charge using telescopic slab billing.

    Parameters
    ----------
    kwh   : Total monthly consumption in kWh (units)
    slabs : List of (slab_width, rate_per_unit) tuples.
            slab_width=None means "unlimited" (last slab).

    Returns
    -------
    energy_charge : float  (₹, rounded to 2 dp)
    """
    remaining = float(kwh)
    charge = 0.0

    for slab_width, rate in slabs:
        if remaining <= 0:
            break
        if slab_width is None:
            # Last open-ended slab
            charge += remaining * rate
            remaining = 0.0
        else:
            units_in_slab = min(remaining, slab_width)
            charge += units_in_slab * rate
            remaining -= units_in_slab

    return round(charge, 2)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def calculate_bill(kwh: float, provider: str, phase_or_load) -> dict:
    """
    Calculate an itemized electricity bill.

    Parameters
    ----------
    kwh           : Predicted monthly consumption (kWh / units)
    provider      : "Torrent Power" or "UGVCL"
    phase_or_load : For Torrent Power → str "1-Phase" or "3-Phase"
                    For UGVCL         → numeric kW sanctioned load (int/float)

    Returns
    -------
    dict with keys:
        energy_charge     (₹)
        fppas             (₹)
        fixed_charge      (₹)
        electricity_duty  (₹)
        total             (₹)
    """
    kwh = max(0.0, float(kwh))

    if provider == "Torrent Power":
        energy_charge = _telescopic_energy_charge(kwh, TORRENT_SLABS)
        phase_key = str(phase_or_load)
        fixed_charge = TORRENT_FIXED.get(phase_key, TORRENT_FIXED["1-Phase"])
    elif provider == "UGVCL":
        energy_charge = _telescopic_energy_charge(kwh, UGVCL_SLABS)
        sanctioned_kw = max(1.0, float(phase_or_load))
        fixed_charge = round(UGVCL_FIXED_PER_KW * sanctioned_kw, 2)
    else:
        raise ValueError(f"Unknown provider: '{provider}'. Use 'Torrent Power' or 'UGVCL'.")

    fppas = round(FPPAS_RATE * kwh, 2)
    duty_base = energy_charge + fppas + fixed_charge
    electricity_duty = round(ELECTRICITY_DUTY_RATE * duty_base, 2)
    total = round(duty_base + electricity_duty, 2)

    return {
        "energy_charge": energy_charge,
        "fppas": fppas,
        "fixed_charge": fixed_charge,
        "electricity_duty": electricity_duty,
        "total": total,
    }


# ---------------------------------------------------------------------------
# Manual verification block
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    test_cases = [
        # (kwh, provider, phase_or_load, label)
        (0,   "Torrent Power", "1-Phase", "Torrent 0 units, 1-Phase"),
        (50,  "Torrent Power", "1-Phase", "Torrent 50 units exactly, 1-Phase"),
        (250, "Torrent Power", "3-Phase", "Torrent 250 units, 3-Phase"),
        (300, "UGVCL",         2,         "UGVCL 300 units, 2 kW load"),
        (100, "UGVCL",         3,         "UGVCL 100 units, 3 kW load"),
    ]

    for kwh, provider, pol, label in test_cases:
        result = calculate_bill(kwh, provider, pol)
        print(f"\n{label}")
        print(f"  Energy Charge : ₹{result['energy_charge']:>10.2f}")
        print(f"  FPPAS         : ₹{result['fppas']:>10.2f}")
        print(f"  Fixed Charge  : ₹{result['fixed_charge']:>10.2f}")
        print(f"  Elect. Duty   : ₹{result['electricity_duty']:>10.2f}")
        print(f"  TOTAL         : ₹{result['total']:>10.2f}")
