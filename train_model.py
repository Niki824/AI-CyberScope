import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

from xgboost import XGBClassifier


df = pd.read_csv("dataset/dataset_phishing.csv")

df["status"] = df["status"].map({
    "legitimate": 0,
    "phishing": 1
})

X = df.drop(columns=["url", "status"])
y = df["status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

print("\nRANDOM FOREST")
print("Accuracy:", accuracy_score(y_test, rf_predictions))
print(classification_report(y_test, rf_predictions))

joblib.dump(rf_model, "models/random_forest_model.pkl")


# XGBoost
xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)

xgb_model.fit(X_train, y_train)
xgb_predictions = xgb_model.predict(X_test)
xgb_probabilities = xgb_model.predict_proba(X_test)[:, 1]

print("\nXGBOOST")
print("Accuracy:", accuracy_score(y_test, xgb_predictions))
print(classification_report(y_test, xgb_predictions))

joblib.dump(xgb_model, "models/xgboost_model.pkl")


# Accuracy Comparison
models = ["Random Forest", "XGBoost"]
accuracies = [
    accuracy_score(y_test, rf_predictions),
    accuracy_score(y_test, xgb_predictions)
]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylim(0.9, 1.0)
plt.tight_layout()
plt.show()


# Confusion Matrix - XGBoost
cm = confusion_matrix(y_test, xgb_predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Phishing"]
)

disp.plot()
plt.title("Confusion Matrix - XGBoost")
plt.tight_layout()
plt.show()


# ROC Curve - XGBoost
fpr, tpr, thresholds = roc_curve(y_test, xgb_probabilities)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - XGBoost")
plt.legend()
plt.tight_layout()
plt.show()


# Feature Importance - Random Forest
importance = rf_model.feature_importances_

feature_importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

top_features = feature_importance_df.head(15)

print("\nTop Important Features:\n")
print(top_features)

plt.figure(figsize=(12, 8))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Top 15 Important Features for Phishing Detection")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()