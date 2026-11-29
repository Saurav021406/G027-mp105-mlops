
import pandas as pd

from check_sentinel import check_sentinel


def make_valid_df():
    """Create a sample dataset with valid values."""

    return pd.DataFrame({
        "record_id": [1],
        "date": ["2026-01-01"],
        "distance_km": [100],
        "weight_kg": [5],
        "hub_backlog": [10],
        "pin_code_tier": [1],
        "declared_value_rs": [500],
        "transfers": [2],
        "service": ["standard"],
        "destination": ["Delhi"],
        "delivery_days": [3]
    })


def test_valid_data_has_no_errors():
    """Valid data should produce an empty validation report."""

    df = make_valid_df()

    result = check_sentinel(df)

    assert result["missing_columns"] == []
    assert result["missing_values"] == {}
    assert result["blank_values"] == {}
    assert result["sentinel_values"] == {}
    assert result["invalid_values"] == {}


def test_missing_required_column():
    """Detect a required column that is missing."""

    df = make_valid_df().drop(columns=["destination"])

    result = check_sentinel(df)

    assert "destination" in result["missing_columns"]


def test_missing_and_blank_values():
    """Detect missing numeric and blank text values."""

    df = make_valid_df()

    df.loc[0, "weight_kg"] = None
    df.loc[0, "service"] = "   "

    result = check_sentinel(df)

    assert result["missing_values"]["weight_kg"] == 1
    assert result["blank_values"]["service"] == 1


def test_multiple_sentinels_in_same_column():
    """Detect multiple sentinel values without overwriting them."""

    df = make_valid_df()

    df["hub_backlog"] = [-1]
    df.loc[1] = df.loc[0].copy()
    df.loc[1, "hub_backlog"] = 9999

    result = check_sentinel(df)

    detected = result["sentinel_values"]["hub_backlog"]

    assert detected == [
        {"value": -1, "count": 1},
        {"value": 9999, "count": 1}
    ]


def test_invalid_distance_and_transfers():
    """Detect documented project-specific invalid values."""

    df = make_valid_df()

    df.loc[0, "distance_km"] = 4600
    df.loc[0, "transfers"] = -2

    result = check_sentinel(df)

    assert result["invalid_values"]["distance_km_above_4500"] == 1
    assert result["invalid_values"]["negative_transfers"] == 1
