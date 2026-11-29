"""Stuck-sensor check.

A stuck sensor keeps sending the same reading for many days in a row.
We sort the rows by date and look, in every numeric column, for a long
unbroken run of one repeated value.

Run:  python src/check_stuck_sensor.py
"""
import pandas as pd
import yaml

SKIP_COLUMNS = ["delivery_days"]  # the target is not a sensor reading


def find_runs(df, column, date_col="date"):
    """Split one column (sorted by date) into runs of the same value.

    Returns a DataFrame with one row per run:
    value, rows, start_date, end_date, days.
    """
    data = df.sort_values(date_col, kind="stable").reset_index(drop=True)
    run_id = (data[column] != data[column].shift()).cumsum()
    dates = pd.to_datetime(data[date_col])
    first, last = dates.groupby(run_id).min(), dates.groupby(run_id).max()
    runs = pd.DataFrame({
        "value": data[column].groupby(run_id).first(),
        "rows": data[column].groupby(run_id).size(),
        "start_date": first.dt.strftime("%Y-%m-%d"),
        "end_date": last.dt.strftime("%Y-%m-%d"),
        "days": (last - first).dt.days + 1,
    })
    return runs.reset_index(drop=True)


def find_stuck_sensors(df, date_col="date", min_days=7, min_rows=10):
    """Find every numeric column that repeats one value for a long run.

    A run counts as stuck when it lasts at least `min_days` calendar days
    and at least `min_rows` rows. Returns a list of dicts, longest first.
    """
    numeric = [c for c in df.select_dtypes(include="number").columns
               if c not in SKIP_COLUMNS]
    stuck = []
    for column in numeric:
        runs = find_runs(df, column, date_col)
        long_runs = runs[(runs["days"] >= min_days) & (runs["rows"] >= min_rows)]
        for run in long_runs.to_dict("records"):  # plain Python values
            stuck.append({"column": column, **run})
    return sorted(stuck, key=lambda r: r["rows"], reverse=True)


if __name__ == "__main__":
    with open("params.yaml") as f:
        params = yaml.safe_load(f)
    train = pd.read_csv(params["paths"]["train"])
    results = find_stuck_sensors(train)
    if not results:
        print("No stuck sensor found.")
    for r in results:
        print(f"STUCK: {r['column']} = {r['value']} from {r['start_date']} "
              f"to {r['end_date']} ({r['rows']} rows, {r['days']} days)")
