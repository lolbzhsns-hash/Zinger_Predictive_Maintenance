"""Shared pieces used by train.py, scenarios.py and app.py: paths, column names,
target construction, feature engineering and the predict helper."""
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT
ART = ROOT

CAT = ["asset_id", "shift"]
# One superset of sensor channels; each station only has some of them, the rest are empty (NaN) for that station.
NUM = ["production_load_pct", "motor_current_a", "vibration_rms_mm_s", "motor_temp_c", "conveyor_speed_m_min",
       "drum_speed_rpm", "pump_pressure_bar", "batter_temp_c", "oil_temp_c", "oil_flow_l_min", "heater_duty_pct",
       "freezer_air_temp_c", "fan_vibration_mm_s", "packaging_rate_pcs_min"]
ENG = ["Current_per_load", "Vibration_per_load"]  # engineered features, see add_features()

ASSETS = pd.read_csv(DATA / "01_asset_register.csv").set_index("asset_id")
FAULTS = list(ASSETS.index)  # ZNG-01 ... ZNG-07: "this station will break down within 24 h" (one scripted failure mode per station)
CLASSES = ["Normal"] + FAULTS  # the multiclass target "Fault Type"
FAULT_MODE = ASSETS["modeled_failure_mode"].to_dict()  # e.g. ZNG-05 -> Oil pump restriction
STAGE = ASSETS["stage"].to_dict()  # e.g. ZNG-05 -> Continuous Fryer

DISCLAIMER = (
    "Prototype decision support for teaching. The model is trained on the SYNTHETIC Nabil Zinger production-line "
    "dataset (ZNG-01 to ZNG-07), not on verified factory measurements; sensor channels and failure modes are unverified. "
    "A prediction does not replace authorised maintenance judgement; site lockout/tagout rules, OEM limits and "
    "local safety regulations always take precedence."
)


def load_dataset():
    """Return (clean dataframe with a 'Fault Type' column, report of what was excluded and why).

    Fault Type is built ONLY from failure_in_next_24h (and the station): the station's code if a breakdown
    follows within 24 h, else Normal. The label is only meaningful while the machine is RUNNING, so rows in
    BREAKDOWN_STOP / PLANNED_STOP are dropped. hours_to_next_breakdown, active_maintenance_event_id and
    the split column never become features (future-derived / audit-only).
    """
    raw = pd.read_csv(DATA / "02_equipment_telemetry_15min.csv", parse_dates=["timestamp"])
    stopped = raw["production_state"] != "RUNNING"
    df = raw[~stopped].copy()
    df["Fault Type"] = df["asset_id"].where(df["failure_in_next_24h"] == 1, "Normal")
    df["day"] = df["timestamp"].dt.date.astype(str)  # CV groups: neighbouring 15-min rows must stay in the same fold
    channels = df[NUM].notna().groupby(df["asset_id"]).any()
    report = {
        "rows_raw": len(raw),
        "excluded_not_running": int(stopped.sum()),
        "rows_kept": len(df),
        "sensor_dropouts_to_impute": int(sum(df.loc[df["asset_id"] == a, c].isna().sum() for a in channels.index for c in channels.columns[channels.loc[a]])),
        "structurally_empty_channels": int((~channels).sum().sum()),
        "duplicate_rows": int(raw.drop(columns=["timestamp"]).duplicated().sum()),
        "split_rows": df["split"].value_counts().to_dict(),
    }
    return df, report


def add_features(X):
    """Load-normalised features, so a reading is judged against the load the machine is running at
    (the SOP/KB says: compare at comparable load). Computed from the inputs only, never from labels."""
    X = X.copy()
    X["Current_per_load"] = X["motor_current_a"] / X["production_load_pct"].clip(lower=1)
    X["Vibration_per_load"] = X["vibration_rms_mm_s"] / X["production_load_pct"].clip(lower=1)
    return X


class AnnModel:
    """Preprocessing + Keras network behind the same predict()/predict_proba() interface as the
    sklearn pipelines, so the comparison code and the app treat every model the same way."""
    classes_ = CLASSES

    def __init__(self, prep, net):
        self.prep, self.net = prep, net

    def predict_proba(self, X):
        return self.net.predict(self.prep.transform(X), verbose=0)

    def predict(self, X):
        return [CLASSES[i] for i in self.predict_proba(X).argmax(axis=1)]


def predict(model, reading):
    """reading: dict with the CAT + NUM keys (None / missing = this station has no such sensor).
    Returns (predicted class, confidence, {class: probability})."""
    frame = pd.DataFrame([reading]).reindex(columns=CAT + NUM).astype({c: float for c in NUM})
    proba = model.predict_proba(frame)[0]
    probs = dict(zip(model.classes_, map(float, proba)))
    label = max(probs, key=probs.get)
    return label, probs[label], probs
