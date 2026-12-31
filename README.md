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

### 3. Exploratory data analysis — upcoming

### 4. Feature engineering — upcoming

### 5. Model building — upcoming

### 6. Model evaluation — upcoming
