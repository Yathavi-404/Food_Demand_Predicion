# Food Demand Prediction

A Python machine learning project that predicts meal demand, measured by `num_orders`, across fulfilment centres using historical order data and meal and centre metadata.

Demand forecasts can help food businesses plan inventory, allocate staff and other resources, and reduce over-ordering and food waste.

## Dataset

The project uses the [Food Demand Forecasting competition data](https://www.kaggle.com/competitions/food-demand-forecasting/data). The source CSV files are stored in `data/raw/`:

| File | Rows | Purpose |
| --- | ---: | --- |
| `train.csv` | 456,548 | Historical order records with the `num_orders` target. |
| `test.csv` | 32,573 | Competition records for which demand predictions are to be generated; it does not contain `num_orders`. |
| `sample_submission.csv` | 32,573 | Example submission layout with `id` and `num_orders` columns. |
| `fulfilment_center_info.csv` | 77 | Fulfilment centre metadata, including city, region, centre type, and operating area. |
| `meal_info.csv` | 51 | Meal metadata, including category and cuisine. |

The competition `test.csv` is distinct from the internal validation set used to compare models. The evaluation notebooks split the labeled training data with `train_test_split(test_size=0.2, random_state=42)`, producing 365,238 training rows and 91,310 validation rows.

## Project structure

```text
Food_Demand_Predicion/
|-- data/
|   |-- raw/
|   |   |-- train.csv
|   |   |-- test.csv
|   |   |-- sample_submission.csv
|   |   |-- fulfilment_center_info.csv
|   |   `-- meal_info.csv
|   `-- processed/
|       |-- cleaned_train.csv
|       |-- X_train.csv
|       `-- y_train.csv
|-- notebooks/
|   |-- 01_data_understanding.ipynb
|   |-- 02_data_cleaning.ipynb
|   |-- 03_exploratory_data_analysis.ipynb
|   |-- 04_feature_engineering.ipynb
|   |-- 05_model_training.ipynb
|   `-- 06_model_evaluation.ipynb
|-- models/
|   |-- random_forest_model.pkl
|   `-- random_forest_small_experiment.pkl
|-- results/
|   |-- mae_comparison.png
|   |-- mse_comparison.png
|   |-- r2_comparison.png
|   |-- model_comparison.csv
|   |-- random_forest_size_comparison.csv
|   `-- submission.csv
|-- src/
|   |-- __init__.py
|   |-- data_preprocessing.py
|   |-- feature_engineering.py
|   |-- train.py
|   |-- predict.py
|   `-- create_submission.py
|-- requirements.txt
|-- README.md
`-- .gitignore
```

The `data/processed/` and `models/` contents shown above are generated project artifacts. `.gitignore` excludes raw and processed data and model files while keeping placeholder files in the data and model directories. The `results/` directory contains evaluation plots and comparison tables.

## Data preparation

Training records are joined with fulfilment centre metadata by `center_id` and meal metadata by `meal_id`. The saved merged training dataset, `data/processed/cleaned_train.csv`, contains 456,548 rows and 15 columns.

Categorical centre, meal category, and cuisine fields are one-hot encoded for modeling. The saved feature matrix `X_train.csv` contains 456,548 rows and 31 features; `y_train.csv` contains the corresponding `num_orders` target values. The competition test features are aligned to the training feature columns in `src/feature_engineering.py`.

## Workflow

The notebooks document the project in this order:

1. `01_data_understanding.ipynb` — inspect the source datasets and target.
2. `02_data_cleaning.ipynb` — clean and merge training data with metadata.
3. `03_exploratory_data_analysis.ipynb` — explore demand and feature relationships.
4. `04_feature_engineering.ipynb` — prepare model features.
5. `05_model_training.ipynb` — train and evaluate regression models on an internal train/validation split.
6. `06_model_evaluation.ipynb` — compare model metrics and investigate Random Forest overfitting.

Reusable preprocessing, feature engineering, training, and prediction functions are also provided in `src/`.

## Model evaluation

Six regressors were compared on the internal validation split using Mean Absolute Error (MAE), Mean Squared Error (MSE), and R² score. Lower MAE and MSE indicate smaller errors; higher R² indicates more variation in `num_orders` explained by the model.

| Model | MAE | MSE | R² score |
| --- | ---: | ---: | ---: |
| Dummy Regressor | 226.9455 | 152,533.9048 | -0.000003 |
| Linear Regression | 161.3330 | 88,997.9309 | 0.416535 |
| Decision Tree | 89.8737 | 36,517.6029 | 0.760593 |
| Random Forest | **67.8000** | **20,398.0900** | **0.866270** |
| Gradient Boosting | 117.6074 | 51,749.0870 | 0.660736 |
| XGBoost | 88.6360 | 29,077.9863 | 0.809367 |

Random Forest had the lowest validation MAE and MSE and the highest validation R², explaining approximately 86.63% of the variation in the target. Its training MAE was 25.36 and training R² was 0.98097, compared with validation MAE 67.80 and validation R² 0.86627. This gap indicates some overfitting, although Random Forest performed best on the internal validation split among the evaluated models.

The evaluation plots are available here:

- [MAE comparison](results/mae_comparison.png)
- [MSE comparison](results/mse_comparison.png)
- [R² comparison](results/r2_comparison.png)

The numeric comparison is also saved in [`results/model_comparison.csv`](results/model_comparison.csv).

## Random Forest experiments

Two Random Forest models were trained and compared.

**Original Random Forest (`random_forest_model.pkl`)**
- 100 trees
- Maximum depth: 52
- Model size: approximately 4.216 GB
- Validation MAE: 67.80
- Validation R²: 0.86627

**Smaller Random Forest (`random_forest_small_experiment.pkl`)**
- 50 trees
- Maximum depth: 30
- Minimum samples split: 5
- Minimum samples leaf: 2
- Model size: approximately 0.733 GB
- Validation MAE: 67.52
- Validation R²: 0.86331

The smaller experiment reduced model storage by approximately 82.61%, with a small decrease in validation R². Both models are preserved for comparison. No final deployment model has been selected.

## Setup

### Requirements

- Python 3.13 or a compatible Python version.
- Git (optional, for cloning the repository).

### Installation

1. Clone or download this repository.
2. Open a terminal in the project root directory.
3. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

4. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
5. Upgrade pip:
   ```powershell
   python -m pip install --upgrade pip
   ```
6. Install the required dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

The notebooks can then be opened using Jupyter Notebook or JupyterLab.

## Generate predictions

The project includes a reusable prediction pipeline in `src/predict.py` and a submission-generation module in `src/create_submission.py`.

From the project root, generate competition predictions using:

```bash
python -m src.create_submission
```

The script uses the saved smaller Random Forest model at `models/random_forest_small_experiment.pkl` and generates predictions for the competition test dataset.

The output is saved to `results/submission.csv` with the required columns:

- `id`
- `num_orders`

The generated submission contains 32,573 rows and passed the following validation checks:

- No missing values.
- No duplicate IDs.
- No negative predictions.
- All predictions are finite.

The CSV is ready for submission to the competition platform.

For prediction values without creating a CSV file, the lower-level function can also be called directly:

```python
from src.predict import make_predictions

predictions = make_predictions()

print("Number of predictions:", len(predictions))
print("First five predictions:", predictions[:5])
```

The function returns a NumPy array containing 32,573 predictions. It does not write a submission file; `src/create_submission.py` uses this function and formats the predictions with the test IDs.

To use the original Random Forest model instead, specify its model path:

```python
predictions = make_predictions(
    model_path="models/random_forest_model.pkl"
)
```


## Current status

Six regression models were evaluated using an internal validation split. Random Forest achieved the best overall validation performance.

Two Random Forest configurations were trained and preserved: the original model and a smaller experimental model. The smaller Random Forest was selected for generating competition predictions because it provides a substantial reduction in model size while maintaining comparable validation performance.

The competition prediction pipeline is implemented in `src/create_submission.py`. It uses the saved smaller Random Forest model to generate predictions for the competition test dataset.

The generated `results/submission.csv` contains 32,573 predictions and passed validation checks for missing values, duplicate IDs, negative predictions, and non-finite values.

The submission file is ready for upload to Kaggle. It has not yet been submitted.

## Technologies

Python, pandas, NumPy, scikit-learn, XGBoost, Joblib, Matplotlib, Seaborn, and Jupyter.
