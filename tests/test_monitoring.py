import numpy as np
import pandas as pd
import yaml

from check_stuck_sensor import find_runs, find_stuck_sensors
from monitor_drift import drift_report
from retrain import should_retrain


def make_sensor_data():
    """60 days, 3 rows per day, random readings; one column stuck for 18 days."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2026-05-01", periods=60).repeat(3)
    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "declared_value_rs": rng.integers(1000, 30000, len(dates)),
        "hub_backlog": rng.integers(100, 5000, len(dates)),
        "delivery_days": rng.integers(1, 10, len(dates)),
    })
    stuck = (df["date"] >= "2026-05-10") & (df["date"] <= "2026-05-27")
    df.loc[stuck, "declared_value_rs"] = 19805
    return df.sample(frac=1, random_state=1)  # shuffled, like a real file


# ---------- stuck sensor ----------

def test_find_runs_counts_repeats():
    df = pd.DataFrame({"date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
                       "x": [5, 5, 5, 7]})
    runs = find_runs(df, "x")
    assert list(runs["value"]) == [5, 7]
    assert list(runs["rows"]) == [3, 1]
    assert runs.loc[0, "days"] == 3


def test_stuck_sensor_found_with_dates():
    results = find_stuck_sensors(make_sensor_data())
    assert len(results) == 1
    r = results[0]
    assert r["column"] == "declared_value_rs"
    assert r["value"] == 19805
    assert r["start_date"] == "2026-05-10"
    assert r["end_date"] == "2026-05-27"
    assert r["rows"] == 18 * 3


def test_no_stuck_sensor_in_clean_data():
    df = make_sensor_data()
    df["declared_value_rs"] = np.random.default_rng(1).integers(1000, 30000, len(df))
    assert find_stuck_sensors(df) == []


# ---------- drift report ----------

def test_drift_report_flags_only_shifted_column():
    rng = np.random.default_rng(0)
    reference = pd.DataFrame({"distance_km": rng.normal(1000, 100, 1000),
                              "weight_kg": rng.normal(10, 2, 1000)})
    current = pd.DataFrame({"distance_km": rng.normal(1600, 100, 1000),
                            "weight_kg": rng.normal(10, 2, 1000)})

    report = drift_report(reference, current, columns=["distance_km", "weight_kg"])

    assert report.iloc[0]["column"] == "distance_km"  # most drifted first
    drifted = dict(zip(report["column"], report["drifted"]))
    assert drifted == {"distance_km": True, "weight_kg": False}


def test_drift_report_same_data_has_no_drift():
    x = pd.DataFrame({"hub_backlog": np.random.default_rng(0).normal(2500, 500, 500)})
    report = drift_report(x, x, columns=["hub_backlog"])
    assert report.loc[0, "psi"] < 0.01
    assert not report.loc[0, "drifted"]


# ---------- retraining trigger ----------

def test_retrain_triggered_above_threshold():
    report = pd.DataFrame({"column": ["distance_km", "weight_kg"], "psi": [4.3, 0.04]})
    retrain, drifted = should_retrain(report, threshold=0.25)
    assert retrain is True
    assert drifted == ["distance_km"]


def test_retrain_not_triggered_below_threshold():
    report = pd.DataFrame({"column": ["distance_km", "weight_kg"], "psi": [0.2, 0.04]})
    assert should_retrain(report, threshold=0.25) == (False, [])


def test_threshold_is_configured_in_params():
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    assert params["monitoring"]["psi_threshold"] == 0.25
