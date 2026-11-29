import pandas as pd


def find_duplicate_rows(df):
    """Return all rows that have duplicate copies."""
    return df[df.duplicated(keep=False)].copy()


def duplicate_summary(df):
    """Generate a summary report of duplicate rows."""
    duplicate_count = int(df.duplicated().sum())
    total_rows = len(df)

    percentage = (
        round((duplicate_count / total_rows) * 100, 2)
        if total_rows else 0.0
    )

    return {
        "total_rows": total_rows,
        "duplicate_rows": duplicate_count,
        "unique_rows": total_rows - duplicate_count,
        "duplicate_percentage": percentage
    }


if __name__ == "__main__":
    data = pd.read_csv("data/raw/train.csv")
    print("Duplicate Row Summary")
    print(duplicate_summary(data))
