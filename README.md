# Diabetes Risk Prediction | CDC BRFSS 2015

## Overview

This project builds and compares classification models to predict diabetes risk using behavioral and health survey data from the CDC's Behavioral Risk Factor Surveillance System (BRFSS). The goal is to identify which lifestyle and health factors most strongly predict diabetes, and to evaluate how model threshold selection affects clinical utility — since in a medical screening context, missing a diabetic patient is more costly than a false positive.

---

## Key Findings

- **All three models achieved ROC-AUC of ~0.82** — logistic regression, XGBoost, and random forest performed nearly identically, suggesting the relationships in this dataset are largely linear. XGBoost's ability to capture non-linear patterns provided minimal additional benefit.
- **High blood pressure is the strongest predictor of diabetes risk** — outperforming BMI, which is counterintuitive given medical literature but consistent with the BRFSS survey design where HighBP captures a broader set of metabolic risk factors.
- **Lifestyle factors carry significant weight** — physical activity, fruit and vegetable consumption, and heavy alcohol use all appear in the top 10 features, reinforcing the behavioral dimension of diabetes risk.
- **Threshold selection matters for clinical use** — at the default 0.5 threshold, the model catches only 32% of diabetics. Lowering to 0.3 improves recall to 64%, which is more appropriate for a screening tool where missing a case is costly.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python | Modeling and analysis |
| Pandas / NumPy | Data manipulation |
| scikit-learn | Logistic regression, random forest, train/test split, scaling, metrics |
| XGBoost | Gradient boosted tree classifier |
| imbalanced-learn | SMOTE for class imbalance |
| Matplotlib / Seaborn | Feature importance visualization |

---

## Dataset

**Source:** [CDC BRFSS 2015 — Diabetes Health Indicators](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset)

- **253,680 rows, 22 columns**
- **Target:** `Diabetes_binary` — 0 (no diabetes) or 1 (diabetic/prediabetic)
- **Class distribution:** ~86% non-diabetic, ~14% diabetic
- **Features:** HighBP, HighChol, BMI, Smoker, Stroke, HeartDiseaseorAttack, PhysActivity, Fruits, Veggies, HvyAlcoholConsump, AnyHealthcare, GenHlth, MentHlth, PhysHlth, DiffWalk, Sex, Age, Education, Income

No missing values — dataset is pre-cleaned from the original BRFSS survey responses.

---

## Methodology

**Class Imbalance — SMOTE:**
The dataset has an 86/14 class split. SMOTE (Synthetic Minority Oversampling Technique) generates synthetic diabetic examples to balance the training set. Applied to training data only — test data is never touched to ensure valid evaluation.

**Feature Scaling:**
StandardScaler applied before logistic regression — required because logistic regression is sensitive to feature magnitude. XGBoost and random forest are tree-based and scale-invariant, so they use the unscaled balanced data directly.

**Train/Test Split:**
80/20 split with stratification to preserve the class ratio in both sets.

---

## Model Results

| Model | ROC-AUC | Diabetic Recall | Diabetic Precision |
|---|---|---|---|
| Logistic Regression | 0.8177 | 0.76 | 0.31 |
| XGBoost | 0.8179 | 0.32 | 0.46 |
| Random Forest | 0.8112 | 0.57 | 0.36 |

All three models cluster tightly around 0.81-0.82 ROC-AUC. The near-identical performance across a linear model (LR) and two ensemble methods (XGBoost, RF) suggests the feature-outcome relationships in this dataset are largely linear — limiting the advantage of more complex models.

**Threshold Analysis (XGBoost):**

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.3 | 0.35 | 0.64 | 0.45 |
| 0.4 | 0.40 | 0.48 | 0.44 |
| 0.5 | 0.46 | 0.32 | 0.37 |
| 0.6 | 0.53 | 0.17 | 0.26 |

For a screening context, a threshold of 0.3 is recommended — catching 64% of diabetics at the cost of increased false positives is the appropriate trade-off when the goal is early identification.

---

## Top Features (XGBoost Importance)

| Rank | Feature | Importance |
|---|---|---|
| 1 | HighBP | 0.136 |
| 2 | Fruits | 0.112 |
| 3 | Smoker | 0.082 |
| 4 | PhysActivity | 0.078 |
| 5 | HighChol | 0.072 |
| 6 | Veggies | 0.069 |
| 7 | Education | 0.054 |
| 8 | HvyAlcoholConsump | 0.050 |
| 9 | DiffWalk | 0.050 |
| 10 | Sex | 0.047 |

---

## Limitations & Future Work

- **BMI not in top 10:** BMI is clinically one of the strongest diabetes predictors, but ranks lower here — likely because HighBP in this dataset captures broader metabolic risk that correlates strongly with BMI. Future work would explore interaction terms between BMI and other metabolic indicators.
- **Survey data limitations:** BRFSS is self-reported, introducing response bias — particularly for behavioral factors like diet and physical activity.
- **Binary target:** This version predicts diabetes vs no diabetes. A future iteration would implement 3-class classification (healthy / prediabetes / diabetic) using the full `Diabetes_012` target to better support early-stage screening.
- **Model complexity ceiling:** All three models plateau around 0.82 ROC-AUC, suggesting the current feature set may be the limiting factor. Adding clinical biomarkers (HbA1c, fasting glucose) would likely improve performance significantly.

---

## How to Run

```bash
git clone https://github.com/Tadongre12/diabetes-risk-prediction.git
cd diabetes-risk-prediction

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

brew install libomp  # Mac only, required for XGBoost

# Download dataset from:
# https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
# Save diabetes_binary_health_indicators_BRFSS2015.csv to data/raw/

python src/model.py
```

---

## Repository Structure

```
diabetes-risk-prediction/
├── data/
│   ├── raw/              # BRFSS CSV (gitignored)
│   └── processed/        # Model outputs and feature importance chart
├── src/
│   └── model.py
└── README.md
```
