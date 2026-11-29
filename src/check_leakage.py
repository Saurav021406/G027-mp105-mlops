import pandas as pd


def check_target_leakage(features, target_column):
    """
    Check whether the target column is accidentally included
    in the feature dataset.
    """
    return target_column in features.columns


def check_train_test_overlap(train, test):
    """
    Check whether identical rows occur in both
    training and testing datasets.
    """
    common_columns = [
        col for col in train.columns
        if col in test.columns
    ]

    if not common_columns:
        return 0

    train_rows = train[common_columns].drop_duplicates()
    test_rows = test[common_columns].drop_duplicates()

    merged = train_rows.merge(
        test_rows,
        on=common_columns,
        how="inner"
    )

    return len(merged)


if __name__ == "__main__":
    train = pd.read_csv("data/raw/train.csv")
    test = pd.read_csv("data/raw/holdout_features.csv")

    target_column = "delivery_days"
    features = train.drop(
        columns=[target_column],
        errors="ignore"
    )

    print("Target Leakage Check:")
    print(check_target_leakage(features, target_column))

    print("Train-Test Overlapping Rows:")
    print(check_train_test_overlap(train, test))
