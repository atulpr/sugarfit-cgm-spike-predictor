from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import pandas as pd
import joblib

from model.explain import generate_explanation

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

app = FastAPI()

model = joblib.load("model/spike_model.joblib")
coef_df = pd.DataFrame({
    "feature": FEATURES,
    "coefficient": model.coef_[0]
})

class CGMRow(BaseModel):
    timestamp: str
    glucose: float
    carbs: float

class PredictRequest(BaseModel):
    user_id: str
    recent_data: List[CGMRow]

@app.post("/predict")
def predict(req: PredictRequest):
    df = pd.DataFrame([r.dict() for r in req.recent_data])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Feature engineering (same logic as training)
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["glucose_delta_30m"] = df["glucose"] - df["glucose"].shift(2)
    df["glucose_delta_60m"] = df["glucose"] - df["glucose"].shift(4)
    df["glucose_slope_30m"] = df["glucose_delta_30m"] / 30.0

    df["carbs_last_30m"] = (
        df["carbs"].shift(1).rolling(window=2, min_periods=1).sum()
    )
    df["carbs_last_60m"] = (
        df["carbs"].shift(1).rolling(window=4, min_periods=1).sum()
    )

    # Time since last meal
    last_meal_time = None
    times = []
    for _, row in df.iterrows():
        if row["carbs"] > 0:
            last_meal_time = row["timestamp"]
            times.append(0)
        elif last_meal_time is None:
            times.append(999)
        else:
            delta = (row["timestamp"] - last_meal_time).total_seconds() / 60
            times.append(delta)

    df["time_since_last_meal"] = times
    df = df.fillna(0)

    latest = df.iloc[-1]
    X = latest[FEATURES].values.reshape(1, -1)

    risk = model.predict_proba(X)[0][1]
    will_spike = bool(risk >= 0.6)

    explanation = generate_explanation(latest, coef_df)

    return {
        "will_spike": will_spike,
        "risk_score": round(float(risk), 2),
        "explanation": explanation
    }
