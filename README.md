# Repeat Purchase and Spend Prediction

**Machine Learning 2026/2027 · NOVA IMS · Homework Group 08 · 2nd submission**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0-150458?logo=pandas&logoColor=white)

Everything & Then Some wants to know, at each purchase, whether the customer will buy again within 90 days and how
much they will spend, so the commercial team can decide whom to contact. We frame two supervised tasks on 6,469
purchases from 2015 to 2025:

- **Classification** of `repeat_purchase_90d`, scored with F1, as in the Kaggle competition.
- **Regression** of the spend in the next 90 days of a purchase that repeats, `spend_next_90d`, scored with the mean
  absolute error (MAE). This is the open-ended section.

## Results

| Task | Final model | Holdout result | Baseline |
|---|---|---|---|
| Classification | Logistic regression, 25 encoded columns, threshold 0.4630 | F1 **0.7798**, precision 0.7793, recall 0.7803, ROC-AUC 0.8057 | F1 0.7525, always predicting a repeat |
| Regression | Tuned random forest | MAE **1,310.9** | MAE 1,792.7, the median |
| Ranking by expected spend | Probability of a repeat × predicted spend | Top 20% of purchases hold 61.8% of the real spend | 60.4% for `spend_365d` alone |

The number of purchases in the last year, `purchase_count_365d`, weighs most in the classification.

## How we validate

- The test purchases are later than every training purchase, so every choice is made on **time-ordered folds** with a
  **90-day gap**, the horizon of the target.
- The last 20% of the purchases form a **holdout that chooses nothing**; it is used once, for the final models.
- Every value learned from the data, the fills, the scaling, the encoding and the feature selection, is **fitted
  inside each training part**.
- A change to the preparation replaces the default only when it wins beyond two standard errors. Among the models
  within one standard error of the best, the simplest is chosen.

## Notebooks

Run them in this order, each from the first cell to the last, from the repository folder. Run notebooks 03 and 04
one after the other, not at the same time.

| # | Notebook | What it does | Writes |
|---|---|---|---|
| 01 | [Business and Data Understanding](Homework_Group08_01_Business_Data_Understanding_2nd_Submission.ipynb) | Business understanding, data understanding without the target, the steps handed to the next notebooks | nothing |
| 02 | [Data Cleaning, Preparation and Feature Engineering](Homework_Group08_02_Data_Cleaning_Preparation_Feature_Engineering_2nd_Submission.ipynb) | Fixed rules, merge, feature engineering, temporal split | `data/train_clean_2nd_Submission.csv` |
| 03 | [Classification](Homework_Group08_03_Classification_Target_Analysis_Feature_Selection_Modeling_Interpretability_2nd_Submission.ipynb) | Target analysis, preparation, feature selection, five algorithms, threshold, holdout, interpretation | `data/classifier_2nd_Submission.joblib`, `data/classification_probabilities_2nd_Submission.csv`, `data/classification_coefficients_2nd_Submission.csv` |
| 04 | [Regression](Homework_Group08_04_Regression_Target_Construction_Analysis_Feature_Selection_Modeling_Explainability_2nd_Submission.ipynb) | Construction of the spend target, feature selection, modeling, explainability | `data/regressor_2nd_Submission.joblib` |
| 05 | [Deployment](Homework_Group08_05_Deployment_2nd_Submission.ipynb) | Predictions for `test.csv` with the same fixed rules and the two saved models; nothing is fitted on `test.csv` | `submissions/ML_Group_08_Version10.csv`, `data/test_predictions_2nd_Submission.csv` |

## Modules

| File | Content | Used by |
|---|---|---|
| `data_understanding_2nd_Submission.py` | Checks and tables of the exploration | 01, 02, 03, 04, and 05 through the two modules that import it |
| `fixed_rules_2nd_Submission.py` | Cleaning rules that learn nothing from the other rows, applied in the same way to `test.csv` | 02, 05 |
| `temporal_validation_2nd_Submission.py` | Temporal holdout with a 90-day gap, time-ordered folds | 01, 02, 03, 04 |
| `modeling_2nd_Submission.py` | The spend target, the preparation pipeline fitted inside each fold, the relevance and selection helpers, the fold scores and their paired comparison | 03, 04, 05, to load the two saved models |
| `model_search_2nd_Submission.py` | `CachedSearchCV`, the hyperparameter search that prepares each fold once | 03, 04 |
| `project_helpers_2nd_Submission.py` | The plot colors and the diverging color map | 01, 03, 04 |

## Getting started

```bash
git clone https://github.com/afonsomorim/Machine_Learning_Project_Group8.git
cd Machine_Learning_Project_Group8
conda env create -f environment_2nd_Submission.yml
conda activate homework_group08_2nd_submission
```

Select `homework_group08_2nd_submission` as the notebook kernel, then place the four files of the competition in
`data/`: `train.csv`, `clientes.csv`, `test.csv` and `sample_submission.csv`. The data is not part of the repository.

## Repository structure

```
├── Homework_Group08_01_…_2nd_Submission.ipynb    five notebooks, run in order
├── …
├── Homework_Group08_05_Deployment_2nd_Submission.ipynb
├── *_2nd_Submission.py                           six modules the notebooks import
├── environment_2nd_Submission.yml                Python version and libraries
└── data/                                         the competition files go here, not tracked
```

## Team

| Student | Student number |
|---|---|
| Afonso Morim | 20260593 |
| Daniel Martins | 20261119 |
| Joel Clement-Holder | 20250538 |
| Rosalina Vieira | 20250516 |
