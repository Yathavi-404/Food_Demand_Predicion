import pandas as pd

from src.data_preprocessing import load_data
from src.predict import make_predictions


def create_submission():
    # Load test IDs
    _, test, _, _ = load_data()

    # Generate predictions using the saved model
    predictions = make_predictions(
        model_path="models/random_forest_small_experiment.pkl"
    )

    # Create submission DataFrame
    submission = pd.DataFrame({
        "id": test["id"],
        "num_orders": predictions
    })

    # Save submission
    submission.to_csv("results/submission.csv", index=False)

    print("Submission created successfully!")
    print("Shape:", submission.shape)
    print(submission.head())


if __name__ == "__main__":
    create_submission()