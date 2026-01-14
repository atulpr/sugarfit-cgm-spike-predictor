import pandas as pd

LOOKAHEAD_STEPS = 8
SPIKE_THRESHOLD = 140

df = pd.read_csv("data/synthetic_cgm.csv", parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

labels = []

for i in range(len(df)):
    future = df.iloc[i+1:i+1+LOOKAHEAD_STEPS]
    if len(future) < LOOKAHEAD_STEPS:
        labels.append(0)
    else:
        labels.append(int(future["glucose"].max() >= SPIKE_THRESHOLD))

df["will_spike"] = labels

df.to_csv("data/synthetic_cgm_labeled.csv", index=False)

print(df["will_spike"].value_counts())
print(df.head())
