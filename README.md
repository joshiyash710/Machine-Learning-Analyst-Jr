# Customer Churn Prediction — Junior ML Analyst Internship

An end-to-end machine learning project predicting **customer churn** for a
telecom subscription service, built across a 5-week virtual internship as a
Junior Machine Learning Analyst. Each week contributes both a **written report**
(`reports/*.docx`) and, where applicable, **runnable Python code**.

The business goal: identify which customers are likely to cancel their
subscription so the retention team can intervene before they leave.

---

## Repository structure

```
ML_Internship/
├── README.md                     <- you are here
├── requirements.txt              <- Python dependencies
├── src/                          <- shared, reusable library
│   ├── config.py                 <- paths, column groups, constants
│   ├── data.py                   <- data loading (+ synthetic fallback)
│   ├── preprocessing.py          <- cleaning + leakage-safe transformer
│   ├── eda.py                    <- exploratory-analysis plots
│   ├── modeling.py               <- models, cross-validation, tuning
│   └── evaluation.py             <- metrics + diagnostic plots
├── week1_project_blueprint/      <- Week 1 (planning; report only)
├── week2_data_exploration/
│   └── run_eda.py                <- Week 2 runnable pipeline
├── week3_model_development/
│   └── run_training.py           <- Week 3 runnable pipeline
├── week4_model_evaluation/
│   └── run_evaluation.py         <- Week 4 runnable pipeline
├── week5_final_report/           <- Week 5 (consolidation; report only)
├── reports/                      <- the 5 Word deliverables (.docx)
├── scripts/download_data.py      <- fetch-instructions for the real dataset
├── data/raw/                     <- put the Kaggle CSV here
└── outputs/                      <- figures, models, metrics (generated)
```

## Weekly deliverables

| Week | Theme | Report | Code |
|------|-------|--------|------|
| 1 | Project blueprint & planning | `reports/Week1_Project_Blueprint.docx` | — |
| 2 | Data exploration & preprocessing | `reports/Week2_Data_Exploration_Report.docx` | `week2_data_exploration/run_eda.py` |
| 3 | Model development & training | `reports/Week3_Model_Development_Report.docx` | `week3_model_development/run_training.py` |
| 4 | Evaluation & optimization | `reports/Week4_Evaluation_Optimization_Report.docx` | `week4_model_evaluation/run_evaluation.py` |
| 5 | Final consolidated report | `reports/Week5_Final_Project_Report.docx` | — |

---

## Quick start

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. (optional) place the real Kaggle dataset — otherwise a synthetic
#    dataset with the identical schema is generated automatically
python scripts/download_data.py

# 3. run the pipeline week by week (run from the repo root)
python week2_data_exploration/run_eda.py
python week3_model_development/run_training.py
python week4_model_evaluation/run_evaluation.py
```

Each script prints a progress log and writes artifacts into `outputs/`.

## Dataset

**IBM Telco Customer Churn** — 7,043 customers, 21 columns (demographics,
subscribed services, account/billing info, and a `Churn` Yes/No label).
Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
and save as `data/raw/telco_customer_churn.csv`.

> **No download? No problem.** If the CSV is absent, `src/data.py` generates a
> statistically similar synthetic dataset with the same schema and realistic
> churn drivers, so the entire pipeline runs out of the box. This keeps the
> repo fully reproducible for evaluation.

## Headline results (real IBM Telco dataset)

| Model | CV ROC-AUC | Test ROC-AUC | Test recall (churn) |
|-------|-----------|--------------|---------------------|
| Majority-class baseline | 0.500 | — | 0.00 |
| Logistic Regression | **0.846** | **0.840** | 0.78 |
| Random Forest | 0.825 | — | 0.47 |

The Random Forest overfits heavily (train AUC 1.000 vs test 0.825), so the
interpretable Logistic Regression is selected as the champion model. Lowering
the decision threshold (0.5 → ~0.30) lifts churn recall from 0.78 to 0.94 for a
recall-focused retention campaign.

*(Numbers come from the real IBM Telco Customer Churn dataset, 7,043 customers.
The synthetic fallback yields very similar figures.)*

## Reproducibility

- All randomness is seeded via `RANDOM_STATE = 42` in `src/config.py`.
- Preprocessing (imputation, scaling, encoding) is fitted **inside**
  cross-validation folds to avoid data leakage.
- Train/test splits are persisted so Weeks 3 and 4 use identical rows.

---

*Author: Yash Joshi · Junior ML Analyst Internship (5-week program).*
