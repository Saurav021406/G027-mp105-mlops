"""Retraining trigger.

1. Build the drift report (src/monitor_drift.py).
2. If any feature's PSI is above monitoring.psi_threshold in params.yaml,
   start retraining (parcel_days.retrain: v2 + the 12% promotion rule).
3. Otherwise keep the current model.

Run:  python src/retrain.py
"""
import pandas as pd

from monitor_drift import drift_report, load_params
from parcel_days.clean import clean_data


def should_retrain(report, threshold):
    """Decide from a drift report whether the model must be retrained.

    Returns (True/False, list of columns whose PSI is above the threshold).
    """
    drifted = report.loc[report["psi"] > threshold, "column"].tolist()
    return len(drifted) > 0, drifted


def main():
    params = load_params()
    threshold = params["monitoring"]["psi_threshold"]
    reference = clean_data(pd.read_csv(params["paths"]["train"]))
    current = pd.read_csv(params["paths"]["later"])

    report = drift_report(reference, current, threshold=threshold,
                          bins=params["monitoring"]["bins"])
    retrain, drifted = should_retrain(report, threshold)

    if not retrain:
        print(f"No PSI above {threshold}: keep the current model.")
        return False

    print(f"Drift above {threshold} in {drifted}: retraining.")
    from parcel_days.retrain import main as run_retrain
    run_retrain()
    return True


if __name__ == "__main__":
    main()
