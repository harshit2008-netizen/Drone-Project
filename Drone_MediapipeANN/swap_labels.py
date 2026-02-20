import pandas as pd

INPUT_CSV = "gesture_data.csv"
OUTPUT_CSV = "gesture_data_swapped.csv"

df = pd.read_csv(INPUT_CSV)

swap_map = {
    "UP": "_TMP_UP",
    "THUMB_UP": "UP",
    "_TMP_UP": "THUMB_UP",

    "DOWN": "_TMP_DOWN",
    "THUMB_DOWN": "DOWN",
    "_TMP_DOWN": "THUMB_DOWN",
}

df["label"] = df["label"].replace(swap_map)

df.to_csv(OUTPUT_CSV, index=False)

print("✅ Labels swapped successfully")
print("📊 New distribution:")
print(df["label"].value_counts())
