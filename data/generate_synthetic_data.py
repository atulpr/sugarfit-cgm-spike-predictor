import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

USER_ID = "USR_001"
START_DATE = datetime(2023, 10, 1)
DAYS = 7
FREQ_MINUTES = 15

MEAL_WINDOWS = {
    "Breakfast": 8,
    "Lunch": 13,
    "Dinner": 20
}

def generate_meal_times(day):
    meal_times = {}
    for meal, hour in MEAL_WINDOWS.items():
        noise = random.randint(-30, 30)
        meal_times[meal] = day + timedelta(hours=hour, minutes=noise)
    return meal_times

def glucose_response(minutes_since_meal, carbs):
    if minutes_since_meal < 0 or minutes_since_meal > 180:
        return 0
    peak = carbs * 0.8
    rise = peak * np.exp(-((minutes_since_meal - 60) ** 2) / (2 * 30 ** 2))
    return rise

rows = []
baseline_glucose = random.randint(90, 105)

for d in range(DAYS):
    day_start = START_DATE + timedelta(days=d)
    meal_times = generate_meal_times(day_start)

    for i in range(int(24 * 60 / FREQ_MINUTES)):
        ts = day_start + timedelta(minutes=i * FREQ_MINUTES)
        glucose = baseline_glucose + np.random.normal(0, 5)
        carbs = 0
        meal_type = "N/A"

        for meal, meal_time in meal_times.items():
            delta_min = (ts - meal_time).total_seconds() / 60
            if delta_min == 0:
                carbs = random.randint(30, 80)
                meal_type = meal
            glucose += glucose_response(delta_min, carbs if carbs > 0 else 60)

        glucose = max(60, min(250, round(glucose, 1)))

        rows.append({
            "user_id": USER_ID,
            "timestamp": ts,
            "glucose": glucose,
            "carbs": carbs,
            "meal_type": meal_type
        })

df = pd.DataFrame(rows)
df = df.sort_values("timestamp").reset_index(drop=True)
df.to_csv("synthetic_cgm.csv", index=False)

print("Rows:", len(df))
print(df.head())
