
from pathlib import Path
import pandas as pd


# Project data directory
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def load_data():
    """
    Load the raw training, test, and metadata datasets.
    """

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    center_info = pd.read_csv(
        DATA_DIR / "fulfilment_center_info.csv"
    )

    meal_info = pd.read_csv(
        DATA_DIR / "meal_info.csv"
    )

    return train, test, center_info, meal_info


def merge_metadata(train, test, center_info, meal_info):
    """
    Merge fulfilment centre and meal information
    into both training and test datasets.
    """

    train = train.merge(
        center_info,
        on="center_id",
        how="left"
    )

    test = test.merge(
        center_info,
        on="center_id",
        how="left"
    )

    train = train.merge(
        meal_info,
        on="meal_id",
        how="left"
    )

    test = test.merge(
        meal_info,
        on="meal_id",
        how="left"
    )

    return train, test


def validate_data(train, test):
    """
    Validate the merged datasets without modifying them.
    """

    if train.isnull().sum().sum() > 0:
        raise ValueError("Training dataset contains missing values.")

    if test.isnull().sum().sum() > 0:
        raise ValueError("Test dataset contains missing values.")

    if "num_orders" not in train.columns:
        raise ValueError("Training target column is missing.")

    if "num_orders" in test.columns:
        raise ValueError("Test dataset should not contain num_orders.")

    print("Data validation successful.")

    print("Training shape:", train.shape)
    print("Test shape:", test.shape)
