import pandas as pd

INP = "gesture_data_swapped.csv"  # if you created it, else use gesture_data.csv
OUT = "gesture_data_clean.csv"

df = pd.read_csv(INP)

# If any leftover temp labels exist, convert them back to correct classes:
df["label"] = df["label"].replace({
    "_TMP_UP": "THUMB_UP",
    "_TMP_DOWN": "THUMB_DOWN"
})

df.to_csv(OUT, index=False)
print("✅ Saved:", OUT)
print(df["label"].value_counts())
