import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

DATA_CSV = "gesture_data.csv"
MODEL_OUT = "gesture_knn.joblib"

# Train KNN only for semantic gestures (recommended)
KEEP = {"NONE","OPEN_PALM","FIST","PEACE","THUMB_UP","THUMB_DOWN","SHOOT"}

def main():
    df = pd.read_csv(DATA_CSV)
    df["label"] = df["label"].astype(str).str.strip()

    df = df[df["label"].isin(KEEP)].copy()

    X = df.drop(columns=["label"]).astype(np.float32).values
    y = df["label"].values

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)

    knn = KNeighborsClassifier(n_neighbors=5, weights="distance")
    knn.fit(Xtr_s, ytr)

    pred = knn.predict(Xte_s)
    print("Accuracy:", accuracy_score(yte, pred))
    print("=== Classification Report ===")
    print(classification_report(yte, pred))

    joblib.dump({"scaler": scaler, "model": knn, "classes": knn.classes_}, MODEL_OUT)
    print("✅ Saved:", MODEL_OUT)

if __name__ == "__main__":
    main()
