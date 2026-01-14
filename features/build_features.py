import pandas as pd
import numpy as np

df = pd.read_csv("data/synthetic_cgm_labeled.csv", parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

df["hour_of_day"] = df["timestamp"].dt.hour

# Glucose deltas (causal)
df["glucose_delta_30m"] = df["glucose"] - df["glucose"].shift(2)
df["glucose_delta_60m"] = df["glucose"] - df["glucose"].shift(4)
df["glucose_slope_30m"] = df["glucose_delta_30m"] / 30.0

# Carb rolling sums (causal)
df["carbs_last_30m"] = (
    df["carbs"]
    .shift(1)
    .rolling(window=2, min_periods=1)
    .sum()
)

df["carbs_last_60m"] = (
    df["carbs"]
    .shift(1)
    .rolling(window=4, min_periods=1)
    .sum()
)

# Time since last meal
last_meal_time = None
time_since = []

for _, row in df.iterrows():
    if row["carbs"] > 0:
        last_meal_time = row["timestamp"]
        time_since.append(0)
    elif last_meal_time is None:
        time_since.append(999)
    else:
        delta = (row["timestamp"] - last_meal_time).total_seconds() / 60
        time_since.append(delta)

df["time_since_last_meal"] = time_since

# Fill remaining NaNs safely
df = df.fillna(0)

df.to_csv("data/model_input.csv", index=False)

print(df.head())
print("Rows:", len(df))
