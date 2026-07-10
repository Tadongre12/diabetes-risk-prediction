import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# Load data
df = pd.read_csv("data/raw/diabetes_binary_health_indicators_BRFSS2015.csv")
print(f"Dataset shape: {df.shape}")
print(f"Target distribution:\n{df['Diabetes_binary'].value_counts()}")

# Features and target
X = df.drop(columns=["Diabetes_binary"])
y = df["Diabetes_binary"]

# 80/20 split, stratified to keep class ratio consistent
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# SMOTE to balance training set - applied to train only, never test
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
print(f"\nAfter SMOTE:\n{pd.Series(y_train_balanced).value_counts()}")

# Scale features for logistic regression
# Fit on train, transform both - avoids data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
print("\n── Logistic Regression ──")
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train_balanced)

lr_pred = lr.predict(X_test_scaled)
lr_prob = lr.predict_proba(X_test_scaled)[:, 1]

print(classification_report(y_test, lr_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, lr_prob):.4f}")

# XGBoost - handles non-linear relationships better than LR
# doesn't need scaling since it's tree-based
print("\n── XGBoost ──")
xgb = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42,
    eval_metric="logloss",
    verbosity=0
)
xgb.fit(X_train_balanced, y_train_balanced)

xgb_pred = xgb.predict(X_test)
xgb_prob = xgb.predict_proba(X_test)[:, 1]

print(classification_report(y_test, xgb_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, xgb_prob):.4f}")

# Feature importance from XGBoost
importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": xgb.feature_importances_
}).sort_values("importance", ascending=False)

print("\nTop 10 features:")
print(importance_df.head(10))

# LR coefficients
lr_coef_df = pd.DataFrame({
    "feature": X.columns,
    "coefficient": lr.coef_[0]
}).reindex(pd.Series(lr.coef_[0]).abs().sort_values(ascending=False).index)

# Export
importance_df.to_csv("data/processed/feature_importance.csv", index=False)
lr_coef_df.to_csv("data/processed/lr_coefficients.csv", index=False)

results_df = X_test.copy()
results_df["actual"] = y_test.values
results_df["xgb_predicted"] = xgb_pred
results_df["xgb_probability"] = xgb_prob
results_df["lr_predicted"] = lr_pred
results_df["lr_probability"] = lr_prob
results_df.to_csv("data/processed/predictions.csv", index=False)

print("\nDone.")
print(f"LR ROC-AUC:  {roc_auc_score(y_test, lr_prob):.4f}")
print(f"XGB ROC-AUC: {roc_auc_score(y_test, xgb_prob):.4f}")


# Random Forest - bagging approach vs XGBoost's boosting
# builds trees independently and averages predictions
print("\n── Random Forest ──")
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_balanced, y_train_balanced)

rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

print(classification_report(y_test, rf_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, rf_prob):.4f}")



# Feature importance chart
plt.figure(figsize=(10, 8))
importance_df_top = importance_df.head(15)
sns.barplot(x="importance", y="feature", data=importance_df_top, color="steelblue")
plt.title("XGBoost Feature Importance - Diabetes Risk Prediction")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig("data/processed/feature_importance.png", dpi=150)
plt.close()
print("Feature importance chart saved.")



# Threshold analysis - default is 0.5, lower threshold catches more diabetics
# useful in medical screening where missing a case is costly
from sklearn.metrics import precision_recall_fscore_support

print("\n── Threshold Analysis (XGBoost) ──")
thresholds = [0.3, 0.4, 0.5, 0.6]
for thresh in thresholds:
    preds = (xgb_prob >= thresh).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_test, preds, average='binary')
    print(f"Threshold {thresh}: Precision={p:.2f} Recall={r:.2f} F1={f:.2f}")



print(f"\nModel Comparison:")
print(f"Logistic Regression ROC-AUC: {roc_auc_score(y_test, lr_prob):.4f}")
print(f"XGBoost ROC-AUC:             {roc_auc_score(y_test, xgb_prob):.4f}")
print(f"Random Forest ROC-AUC:       {roc_auc_score(y_test, rf_prob):.4f}")
print(f"\nRecommended threshold for screening use case: 0.3 (recall=0.64)")