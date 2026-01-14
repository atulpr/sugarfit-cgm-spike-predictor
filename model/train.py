import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

FEATURES = [
    "glucose",
    "glucose_delta_30m",
    "glucose_delta_60m",
    "glucose_slope_30m",
    "carbs_last_30m",
    "carbs_last_60m",
    "time_since_last_meal",
    "hour_of_day",
]

df = pd.read_csv("data/model_input.csv", parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

X = df[FEATURES]
y = df["will_spike"]

split_idx = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred_proba = model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, y_pred_proba)
print("ROC-AUC:", round(auc, 3))
print(classification_report(y_test, y_pred_proba >= 0.6))

# Save model
import joblib
joblib.dump(model, "model/spike_model.joblib")

# Save feature importance
coef_df = pd.DataFrame({
    "feature": FEATURES,
    "coefficient": model.coef_[0]
}).sort_values("coefficient", ascending=False)

print(coef_df)
