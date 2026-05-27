import pandas as pd
import joblib

df = pd.read_csv("dataset/dataset_phishing.csv")

X = df.drop(columns=["url", "status"])

feature_columns = list(X.columns)

joblib.dump(feature_columns, "models/feature_columns.pkl")

print("Feature columns saved successfully.")
print("Total features:", len(feature_columns))