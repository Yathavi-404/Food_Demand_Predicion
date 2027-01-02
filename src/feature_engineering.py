
import pandas as pd


def encode_features(train, test):
    """
    Apply One-Hot Encoding to training and test datasets.
    """

    categorical_cols = train.select_dtypes(
        include=["object", "str"]
    ).columns.tolist()

    train_encoded = pd.get_dummies(
        train,
        columns=categorical_cols,
        dtype=int
    )

    test_encoded = pd.get_dummies(
        test,
        columns=categorical_cols,
        dtype=int
    )

    # Separate target variable
    y = train_encoded["num_orders"]

    # Remove ID and target from training features
    X = train_encoded.drop(
        columns=["id", "num_orders"]
    )

    # Remove ID from competition test features
    X_test = test_encoded.drop(
        columns=["id"]
    )

    # Align test features with training features
    X_test = X_test.reindex(
        columns=X.columns,
        fill_value=0
    )

    # Validate feature consistency
    if not X.columns.equals(X_test.columns):
        raise ValueError("Training and test features do not match.")

    if X.shape[1] != 31:
        raise ValueError(
            f"Expected 31 features, but received {X.shape[1]}."
        )

    return X, y, X_test
