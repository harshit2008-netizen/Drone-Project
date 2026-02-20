import pandas as pd

CSV_FILE = "gesture_data_clean.csv"
def main():
    df = pd.read_csv(CSV_FILE)

    print("\n📊 Samples per gesture:\n")
    counts = df["label"].value_counts()

    for label, cnt in counts.items():
        print(f"{label:12s} : {cnt}")

    print("\nTotal samples:", len(df))

if __name__ == "__main__":
    main()
