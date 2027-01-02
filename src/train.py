
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split features and target into training and validation datasets.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test


def train_random_forest(X_train, y_train):
    """
    Train a Random Forest using the smaller model configuration.
    """

    model = RandomForestRegressor(
        n_estimators=50,
        max_depth=30,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model
