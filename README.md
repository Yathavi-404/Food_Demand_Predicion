# Food Demand Prediction

A Python machine learning project to explore historical meal order data and
forecast demand across fulfilment centres. The prediction target is
`num_orders`, the number of orders for a meal at a fulfilment centre on a given
date.

## Why forecast food demand?

Reliable demand forecasts can help businesses reduce food waste, plan
inventory, allocate resources, and make better operational decisions.

## Dataset

This project uses the [Food Demand Forecasting competition dataset on
Kaggle](https://www.kaggle.com/competitions/food-demand-forecasting/data).
Download the files manually from the competition's **Data** page, then place
the original CSV files in `data/raw/`:

| File | Description |
| --- | --- |
| `train.csv` | Historical training rows, including `num_orders` |
| `test_QoiMO9B.csv` | Rows for which demand must be predicted |
| `meal_info.csv` | Meal metadata |
| `fulfilment_center_info.csv` | Fulfilment centre metadata |
| `sample_submission_hSlSoT6.csv` | Example submission format |

Keep the downloaded source files unchanged. Raw and processed data are
excluded from Git; the `.gitkeep` files preserve the empty folders.

## Project structure

```text
Food_Demand_Predicion/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_training.ipynb
│   └── 06_model_evaluation.ipynb
│
├── models/
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

- **Notebooks:** Used for data understanding, cleaning, exploratory data
  analysis, feature engineering, model training, and evaluation.
- **`src/`:** Contains reusable Python modules for data preprocessing, feature
  engineering, model training, and prediction.
- **`models/`:** Stores trained machine learning model artifacts.

## Workflow

1. Collect and inspect the competition data.
2. Explore order patterns and relationships in the data.
3. Clean the data and prepare features.
4. Train regression models to predict `num_orders`.
5. Evaluate model performance.
6. Generate predictions in the sample submission format.

## Technologies

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, and Jupyter Notebook.

## Getting started

Use Python 3.10 or newer. From the project root, create and activate a virtual
environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate it with `source .venv/bin/activate`.

## Project status

### 1. Data understanding — completed

- Loaded and explored the datasets.
- Analyzed weekly food demand.
- Explored cuisine and food category distributions.
- Analyzed fulfilment centre demand.
- Examined numerical correlations using a heatmap.

### 2. Data cleaning — completed

- Checked missing values and duplicate records.
- Investigated invalid and unusual values.
- Analyzed outliers using box plots.
- Merged the three datasets using `meal_id` and `center_id`.
- Validated the merged dataset.
- Saved the cleaned dataset as `data/processed/cleaned_train.csv`.

**Final dataset:**

- Rows: 456,548
- Columns: 15
- Missing values: 0
- Duplicate rows: 0

### 3. Exploratory data analysis — completed

- Completed exploratory data analysis in `03_exploratory_data_analysis.ipynb`.

### 4. Feature engineering — completed

- Completed feature engineering in `03_exploratory_data_analysis.ipynb`.
- Saved the model input features as `X_train.csv` and the target as `y_train.csv`.
- `X_train.csv` contains 456,548 rows and 31 features.
- `y_train.csv` contains 456,548 target values for `num_orders`.

### 5. Model building — in progress

- Created `05_model_training.ipynb`.
- Implemented and evaluated six regression models using an 80:20 train-test split
  with `random_state=42`.
- Compared the models using Mean Absolute Error (MAE), Mean Squared Error (MSE),
  and R² score.
- Investigated the workflow for possible data leakage.

## Machine Learning Model Development

The project includes the implementation and evaluation of six regression
models to predict food demand (`num_orders`).

### Completed Models

| Model | MAE | MSE | R² Score |
| --- | ---: | ---: | ---: |
| Dummy Regressor (Baseline) | 226.95 | 152,533.90 | ~0.0000 |
| Linear Regression | 161.33 | 88,997.93 | 0.4165 |
| Decision Tree Regressor | 89.87 | 36,517.60 | 0.7606 |
| Random Forest Regressor | 67.80 | 20,398.09 | 0.8663 |
| Gradient Boosting Regressor | 117.6074 | 51,749.0870 | 0.6607 |
| XGBoost Regressor | 88.6360 | 29,077.9863 | 0.8094 |

**Current best model:** Random Forest Regressor

Random Forest achieved the best testing performance among the six implemented
models, with the lowest MAE and MSE and the highest R? score.

### Model 05 - Gradient Boosting Regressor

**Model parameters**

- `n_estimators = 100`
- `learning_rate = 0.1`
- `max_depth = 3`
- `min_samples_split = 2`
- `loss = 'squared_error'`
- `random_state = 42`

**Testing performance**

| Metric | Score |
| --- | ---: |
| MAE | 117.6074 |
| MSE | 51,749.0870 |
| R² Score | 0.6607 |

**Overfitting investigation**

| Metric | Training | Testing |
| --- | ---: | ---: |
| MAE | 118.3710 | 117.6074 |
| R² Score | 0.660711 | 0.660736 |

The Gradient Boosting Regressor achieved an R² score of approximately 0.6607,
explaining 66.07% of the variation in food demand on the testing dataset.

Training and testing performance were almost identical, indicating no significant
evidence of overfitting.

However, its predictive performance was weaker than the Decision Tree and Random
Forest models using the current parameters. Random Forest remains the best-performing
model among the six models evaluated.

### Random Forest Evaluation

Training and testing performance:

| Metric | Training | Testing |
| --- | ---: | ---: |
| MAE | 25.36 | 67.80 |
| R² Score | 0.98097 | 0.86627 |

The difference between training and testing performance indicates signs of
overfitting. However, the model maintains strong predictive performance on
unseen testing data.

On the test dataset, the Random Forest Regressor achieved an MAE of 67.80, an
MSE of 20,398.09, and an R² score of 0.8663. Actual and predicted orders show a
strong relationship, and most predictions are relatively close to the observed
values. Errors become more variable at higher demand levels, with some unusually
high-demand observations producing larger errors.

Residual analysis was used to inspect prediction errors and possible
heteroscedasticity. This included an actual-versus-predicted scatter plot,
residual calculations, and a residual distribution histogram.

The trained model is saved at `models/random_forest_model.pkl` using Joblib. It
was loaded and tested successfully, confirming that it can generate predictions
without retraining.

### Data Leakage Investigation

A data leakage investigation was conducted before proceeding with additional
models.

The following areas were checked:

- Center and meal information merging.
- One-hot encoding.
- Separation of input features (`X`) and target (`y`).
- Exclusion of the `id` identifier and `num_orders` target from model features.
- 80/20 train-test split.
- Consistent training and testing datasets across all six models.
- Model training and prediction dataset usage.
- Statistical preprocessing operations.
- Loading of saved feature and target datasets.

No evidence of data leakage was identified in the operations investigated.
Further validation may be considered as the project develops.

### 6. Model evaluation ? completed

Six regression models were compared on the same test set using Mean Absolute
Error (MAE), Mean Squared Error (MSE), and R? score. Lower MAE and MSE indicate
smaller prediction errors; a higher R? indicates that the model explains more
of the variation in `num_orders`.

| Model | MAE | MSE | R? Score |
| --- | ---: | ---: | ---: |
| Dummy Regressor | 226.9455 | 152,533.9048 | -0.000003 |
| Linear Regression | 161.3330 | 88,997.9309 | 0.416535 |
| Decision Tree Regressor | 89.8737 | 36,517.6029 | 0.760593 |
| Random Forest Regressor | **67.8000** | **20,398.0900** | **0.866270** |
| Gradient Boosting Regressor | 117.6074 | 51,749.0870 | 0.660736 |
| XGBoost Regressor | 88.6360 | 29,077.9863 | 0.809367 |

The MAE, MSE, and R? comparison visualizations help inspect relative model
performance. Random Forest is the selected final model: it achieved the lowest
test MAE and MSE and the highest test R?, explaining approximately 86.63% of
the variation in demand.

Its training MAE (25.36) and R? (0.98097) are substantially stronger than its
testing MAE (67.80) and R? (0.86627), showing a training-to-test performance
gap and some overfitting. Despite this gap, it had the strongest test-set
performance among the evaluated models.

The trained Random Forest model is saved as `models/random_forest_model.pkl`.
It was reloaded successfully and verified to generate predictions.

### Next steps

- Use the saved model to generate demand predictions in the required submission
  format.
- Consider tuning the Random Forest model to reduce the training-to-test
  performance gap while preserving test-set accuracy.
