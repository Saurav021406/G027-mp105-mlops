
"""Validate required values and sentinel values in parcel data."""

import pandas as pd
import yaml


REQUIRED_COLUMNS = [
    "record_id",
    "date",
    "distance_km",
    "weight_kg",
    "hub_backlog",
    "pin_code_tier",
    "declared_value_rs",
    "transfers",
    "service",
    "destination",
    "delivery_days",
]

SENTINEL_VALUES = [-1, -999, -9999, 9999, 999999, 999999999]


def check_sentinel(df):
    """Return missing, blank, sentinel and invalid-value findings."""

    report = {
        "missing_columns": [],
        "missing_values": {},
        "blank_values": {},
        "sentinel_values": {},
        "invalid_values": {},
    }

    # 1. Check whether required columns exist.
    report["missing_columns"] = [
        col for col in REQUIRED_COLUMNS if col not in df.columns
    ]

    # Check only columns that are present.
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            continue

        # 2. Count missing values.
        missing_count = int(df[column].isna().sum())
        if missing_count:
            report["missing_values"][column] = missing_count

        # 3. Count blank text values.
        if pd.api.types.is_object_dtype(df[column]) or \
                pd.api.types.is_string_dtype(df[column]):
            blank_count = int(
                df[column].fillna("").astype(str).str.strip().eq("").sum()
            )
            if blank_count:
                report["blank_values"][column] = blank_count

        # 4. Detect common sentinel values in numeric columns.
        if pd.api.types.is_numeric_dtype(df[column]):
            detected = []
            for value in SENTINEL_VALUES:
                count = int((df[column] == value).sum())
                if count:
                    detected.append({
                        "value": value,
                        "count": count
                    })

            if detected:
                report["sentinel_values"][column] = detected

    # 5. Apply documented project validation rules.
    if "distance_km" in df.columns:
        count = int((df["distance_km"] > 4500).sum())
        if count:
            report["invalid_values"]["distance_km_above_4500"] = count

    if "transfers" in df.columns:
        count = int((df["transfers"] < 0).sum())
        if count:
            report["invalid_values"]["negative_transfers"] = count

    return report


if __name__ == "__main__":
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    train_path = params["paths"]["train"]
    df = pd.read_csv(train_path)

    findings = check_sentinel(df)
    print("Sentinel and Required Value Validation:")
    print(findings)
