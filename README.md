# Telco Customer Churn Prediction

Predicting which telecom customers are likely to leave (churn) using three classification models: **K-Nearest Neighbours**, **Logistic Regression** and **Random Forest**.

| | |
|---|---|
| **Module** | CM2604 – Machine Learning |
| **Coursework** | Part 01 – Individual Assignment |
| **Student** | R. A. Pulsitha Thisan Peiris (2609837) |

## Overview

Customer churn is costly for telecom providers, so spotting at-risk customers early lets a business act before they leave. This project:

1. Explores the dataset to find the factors linked to churn (`01_eda.ipynb`).
2. Cleans the data, engineers features, and trains three models. Each is tuned with `GridSearchCV` and compared on metrics suited to imbalanced data (`02_modelling.ipynb`).

## Dataset

- **Source:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle)
- **File:** `Data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 customers × 21 columns
- **Target:** `Churn` (Yes/No). About 26.5% of customers churn, so the classes are imbalanced.

The columns cover customer demographics, subscribed services (phone, internet, add-ons) and account details (tenure, contract, payment method, charges).

## Project Structure

```
telco-churn-ml/
├── Data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── Figures/                 # Plots exported by the notebooks
├── Results/
│   └── model_results.csv    # Test-set metrics for every model
├── 01_eda.ipynb             # Exploratory data analysis
├── 02_modelling.ipynb       # Cleaning, feature engineering, modelling, evaluation
├── requirements.txt
└── README.md
```

## Getting Started

**Prerequisites:** Python 3.10 or later.

1. Clone the repository:

   ```bash
   git clone https://github.com/PulsithaThisan/Telco-Churn-ML-2609837.git
   cd Telco-Churn-ML-2609837
   ```

2. (Optional) Create and activate a virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch Jupyter and run the notebooks in order:

   ```bash
   jupyter notebook
   ```

   Open `01_eda.ipynb`, then `02_modelling.ipynb`. In each one, use **Kernel → Restart & Run All**. The notebooks save their figures to `Figures/` and the results table to `Results/`.

## Methodology

**Data cleaning**
- Dropped `customerID` (an identifier) and `gender` (no relationship with churn, and a protected attribute).
- Converted `TotalCharges` to numeric. Its 11 blanks are customers with tenure 0, so they were filled with 0.
- Mapped `SeniorCitizen` to Yes/No and `Churn` to 1/0.

**Feature engineering**
- Merged "No internet service" and "No phone service" into "No".
- Added `NumAddOns`, the number of add-on services per customer.
- Added `TenureGroup` (0–12, 13–24, 25–48, 49–72 months).

**Preprocessing and training**
- 80/20 train/test split, stratified on `Churn`, with `random_state = 42`.
- `StandardScaler` for numeric features and `OneHotEncoder` for categorical features. Both sit inside a scikit-learn `Pipeline` to prevent data leakage.
- Each model is tuned with `GridSearchCV` using stratified 5-fold cross-validation, optimising **F1**.
- Evaluation uses accuracy, precision, recall, F1 and ROC-AUC on the held-out test set.

## Results

Test-set performance (see `Results/model_results.csv`):

| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | Baseline | 0.759 | 0.551 | 0.492 | 0.520 | 0.775 |
| KNN | Tuned | 0.780 | 0.595 | 0.537 | 0.565 | 0.831 |
| Logistic Regression | Baseline | 0.800 | 0.656 | 0.516 | 0.578 | 0.843 |
| Logistic Regression | Tuned | 0.746 | 0.514 | 0.797 | 0.625 | 0.841 |
| Random Forest | Baseline | 0.782 | 0.614 | 0.484 | 0.541 | 0.825 |
| Random Forest | Tuned | 0.764 | 0.539 | 0.781 | **0.638** | **0.842** |

**Best hyperparameters**
- **KNN:** `n_neighbors=31`, `weights="uniform"`, `metric="euclidean"`
- **Logistic Regression:** `C=0.01`, L2 penalty, `class_weight="balanced"`
- **Random Forest:** `n_estimators=100`, `max_depth=15`, `min_samples_leaf=5`, `max_features="sqrt"`, `class_weight="balanced"`

The tuned **Random Forest** has the best F1, and the tuned **Logistic Regression** is a close second with the highest recall. Using `class_weight="balanced"` traded some accuracy for much higher recall: the tuned models catch about 78–80% of churners, compared with about 50% for the baselines. That trade suits churn prediction, where missing a churner usually costs more than a false alarm.

## Technologies

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Jupyter
