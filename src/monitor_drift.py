"""Data-drift report: compare current data with the reference (training) data.

For every numeric feature we compute the PSI (Population Stability Index)
and mark the feature as drifted when PSI is above the threshold set in
params.yaml (monitoring.psi_threshold).

PSI guide: below 0.1 no change, 0.1 to 0.25 small change, above 0.25 big change.

Run:  python src/monitor_drift.py
"""
import json
import os

import pandas as pd
import yaml

from parcel_days.clean import clean_data
from parcel_days.monitor import NUMERIC, psi


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def drift_report(reference, current, columns=None, threshold=0.25, bins=10):
    """Return a DataFrame with one row per column: psi and drifted (True/False).

    Rows are sorted so the most drifted column comes first.
    """
    columns = columns or [c for c in NUMERIC if c in reference and c in current]
    rows = []
    for column in columns:
        value = psi(reference[column].dropna(), current[column].dropna(), bins=bins)
        rows.append({"column": column,
                     "psi": round(value, 4),
                     "drifted": bool(value > threshold)})
    report = pd.DataFrame(rows).sort_values("psi", ascending=False)
    return report.reset_index(drop=True)


def save_report(report, threshold, path="reports/drift_report.json"):
    """Write the report as JSON so it can be kept as monitoring evidence."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "threshold": threshold,
        "most_drifted": report.iloc[0]["column"],
        "drifted_columns": report.loc[report["drifted"], "column"].tolist(),
        "psi": dict(zip(report["column"], report["psi"])),
    }
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return payload


if __name__ == "__main__":
    params = load_params()
    threshold = params["monitoring"]["psi_threshold"]
    reference = clean_data(pd.read_csv(params["paths"]["train"]))
    current = pd.read_csv(params["paths"]["later"])

    report = drift_report(reference, current, threshold=threshold,
                          bins=params["monitoring"]["bins"])
    print(report.to_string(index=False))
    payload = save_report(report, threshold, params["monitoring"]["report_path"])
    print("most drifted:", payload["most_drifted"])
    print("drifted columns:", payload["drifted_columns"] or "none")
