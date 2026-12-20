# Predicting 30-Day Patient Readmission

A machine learning case study that asks whether hospital admission data can predict which patients will be readmitted within 30 days of discharge. The project follows the full workflow in Python (audit, preprocessing, EDA, feature selection, model building, evaluation) with leak-free pipelines and a single hold-out test.

> **Headline result:** after a clean audit, four tuned algorithms and a one-time test on 600 unseen patients, no model beats chance (best test ROC-AUC **0.503**, chance = 0.500). The recorded fields carry almost no information about readmission. The project reports this honestly and recommends what data to collect next.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange) ![License](https://img.shields.io/badge/License-MIT-green)

---

## Table of contents

1. [Business problem](#business-problem)
2. [Dataset](#dataset)
3. [Repository contents](#repository-contents)
4. [Methodology](#methodology)
5. [Key results](#key-results)
6. [Getting started](#getting-started)
7. [Limitations and ethics](#limitations-and-ethics)
8. [Recommendations](#recommendations)
9. [References](#references)
10. [Author and licence](#author-and-licence)

---

## Business problem

Unplanned readmissions within 30 days are costly for hospitals and funders, disruptive for patients and often avoidable with timely follow-up. A healthcare startup wants a model that estimates readmission risk so that nurses can phone the right patients first. The model must be accurate as the data allow, understandable and honestly evaluated.

## Dataset

| Item | Detail |
|---|---|
| File | `Expanded_Patient_Readmission_Data_1.csv` |
| Records | 3,000 hospital admissions (one row each) |
| Fields | 10 |
| Target | `Readmission` (Yes / No within 30 days) |
| Class balance | 866 readmitted (28.9%), 2,134 not readmitted (71.1%) |

| Field | Type | Description |
|---|---|---|
| Patient ID | Integer | Record identifier (excluded from modelling) |
| Age | Numeric | Age at admission, 18 to 89 |
| Gender | Categorical | Female / Male |
| Admission Type | Categorical | Elective / Emergency |
| Length of Stay | Numeric | Days, 1 to 29 |
| Number of Diagnoses | Numeric | 1 to 9 |
| Blood Pressure | Numeric | mmHg at admission, 60 to 179 |
| Blood Sugar Levels | Numeric | mg/dL at admission, 51 to 199 |
| Previous Admissions | Numeric | 0 to 4 |
| Readmission | Target | Yes / No |

> **Data privacy:** the dataset is teaching data with no identifiable individuals, but it should be handled as real patient data. It is **not included** in this repository. Do not share it outside the course or attempt to link it to other data.

## Repository contents

```
.
├── README.md
├── notebooks/
│   └── Patient_Readmission_Code.ipynb        # Full analysis code
├── reports/
│   ├── Patient_Readmission_Report.pdf        # 15-page written report
│   └── Patient_Readmission_Report.docx       # Editable version
├── presentation/
│   └── Patient_Readmission_Presentation.pptx # 13-slide deck
├── dashboard/
│   └── Patient_Readmission_Dashboard.xlsx    # Interactive Excel dashboard
└── data/                                     # (not committed) place the CSV here
```

## Methodology

1. **Data preprocessing:** audited types, missing values, duplicates, label consistency, ranges and IQR outliers before changing anything. The data was complete and clean, so no rows were removed or imputed. Defensive rules (median / mode imputation, label cleaning, `handle_unknown="ignore"`) remain in the pipeline for future exports. Categoricals were one-hot encoded and numerics standardised inside a scikit-learn `Pipeline`.
2. **Train/test split:** stratified 80/20 (2,400 train / 600 test, `random_state=42`) made **before** any imputer, scaler or model was fitted.
3. **Exploratory data analysis:** target balance, distributions, readmission rates by group, box plots by outcome and a correlation matrix.
4. **Feature selection (training data only):** chi-square and Mann-Whitney U tests with effect sizes, mutual information, random-forest and permutation importance, and L1 logistic regression, ending in a keep/drop decision table.
5. **Model building:** stratified dummy baseline plus logistic regression, decision tree, random forest and gradient boosting, compared on identical 5-fold stratified CV using ROC-AUC. Class imbalance handled with `class_weight="balanced"` and threshold tuning. `GridSearchCV` used for all four algorithms.
6. **Evaluation:** one-time test-set scoring (accuracy, precision, recall, F1, ROC-AUC, average precision), confusion matrices, ROC and precision-recall curves, threshold analysis, learning and validation curves for overfitting.

## Key results

| Model (tuned) | CV ROC-AUC | Test ROC-AUC | Test recall @ 0.50 |
|---|---|---|---|
| **Decision Tree (final)** | 0.523 | 0.503 | 0.457 |
| Random Forest | 0.520 | 0.480 | 0.277 |
| Gradient Boosting | 0.511 | 0.481 | 0.000 |
| Logistic Regression | 0.494 | 0.492 | 0.474 |
| Baseline (stratified dummy) | 0.511 | 0.500 | 0.295 |

- Every statistical test returned p > 0.11 with negligible effect sizes (Cramér's V ≤ 0.032, rank-biserial ≤ 0.032).
- No predictor correlates with readmission above |r| = 0.03.
- Untuned trees and forests overfit severely (training AUC ≈ 1.0 vs CV AUC ≈ 0.51).
- At the recommended threshold of 0.46, recall is 0.543 but precision is 0.284, close to the 28.9% base rate, and 55% of patients are flagged. That is no better than random selection.

## Getting started

### Prerequisites

- Python 3.10+
- Jupyter Notebook or JupyterLab

### Installation

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas numpy matplotlib seaborn scipy scikit-learn jupyter openpyxl
```

### Run the analysis

1. Place `Expanded_Patient_Readmission_Data_1.csv` in the `data/` folder.
2. If the notebook loads data from a Spark / Databricks table, replace that cell with:
   ```python
   import pandas as pd
   patients = pd.read_csv("data/Expanded_Patient_Readmission_Data_1.csv")
   ```
3. Launch Jupyter and run the notebook from top to bottom:
   ```bash
   jupyter notebook notebooks/Patient_Readmission_Code.ipynb
   ```

### Excel dashboard

Open `Patient_Readmission_Dashboard.xlsx` and use the yellow **Gender** and **Admission** dropdowns on the Dashboard sheet. KPI cards and charts recalculate from the Data sheet. The Model Results sheet holds static values computed in Python.

## Limitations and ethics

- **No ranking power:** with ROC-AUC near 0.50, the model must not be used to decide who receives follow-up.
- **Missing drivers:** no discharge destination, comorbidity index, medication count, social support or follow-up data (the components of the LACE index).
- **Likely synthetic data:** near-uniform distributions and absent clinical gradients suggest simplified data.
- **Single source, no temporal validation.**
- **Fairness and privacy:** audit error rates across Age and Gender before any deployment, treat all data as patient data (e.g. POPIA), and keep a human in the loop.

## Recommendations

1. Do not deploy this model for patient triage.
2. Collect richer clinical data (LACE components, comorbidities, discharge details) and more admissions.
3. Re-run the reproducible pipeline on the richer export and validate on a later time period.
4. Calibrate probabilities and run a fairness audit before any live use.

## References

- Kansagara, D. et al. (2011) 'Risk prediction models for hospital readmission: a systematic review', *JAMA*, 306(15), pp. 1688–1698.
- van Walraven, C. et al. (2010) 'Derivation and validation of an index to predict early death or unplanned readmission after discharge from hospital to the community', *CMAJ*, 182(6), pp. 551–557.
- Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.

## Author and licence

Khutso Monyebodi
Module: Programming (Python), BrightLearn Machine Learning Case Study (2026)
