import pandas as pd

df = pd.read_csv("gesture_data.csv", header=None)

# Last column is label
df.columns = [f"f{i}" for i in range(df.shape[1]-1)] + ["label"]

df.to_csv("gesture_data_fixed.csv", index=False)

print("✅ Fixed CSV saved as gesture_data_fixed.csv")
