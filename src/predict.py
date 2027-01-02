
import joblib

from src.data_preprocessing import load_data, merge_metadata
from src.feature_engineering import encode_features


def make_predictions(model_path="models/random_forest_small_experiment.pkl"):
    # Step 1: Load datasets
    train, test, center_info, meal_info = load_data()

    # Step 2: Merge metadata
    train, test = merge_metadata(
        train,
        test,
        center_info,
        meal_info
    )

    # Step 3: Generate features
    X, y, X_test = encode_features(train, test)

    # Step 4: Load the trained model
    model = joblib.load(model_path)

    # Step 5: Generate predictions
    predictions = model.predict(X_test)

    return predictions
