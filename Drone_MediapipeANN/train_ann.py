import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

DATA_CSV = "gesture_data_clean.csv"
MODEL_OUT = "gesture_ann.joblib"

def augment_landmarks(X, copies=2, noise_std=0.02, scale_jitter=0.05, rot_deg=12):
    """
    X shape: (N, 63) as [x0,y0,z0,x1,y1,z1,...]
    Augmentation (on normalized coords):
      - add small gaussian noise
      - random scaling
      - small rotation in x-y plane (z unchanged)
    """
    X = X.astype(np.float32)
    N = X.shape[0]
    out = [X]

    # reshape to (N, 21, 3)
    pts = X.reshape(N, 21, 3)

    for _ in range(copies):
        P = pts.copy()

        # noise
        P += np.random.normal(0.0, noise_std, size=P.shape).astype(np.float32)

        # scale jitter
        s = np.random.uniform(1.0 - scale_jitter, 1.0 + scale_jitter, size=(N, 1, 1)).astype(np.float32)
        P *= s

        # rotation (x-y plane)
        ang = np.random.uniform(-rot_deg, rot_deg, size=(N,)).astype(np.float32) * (np.pi / 180.0)
        cos = np.cos(ang).reshape(N, 1)
        sin = np.sin(ang).reshape(N, 1)

        x = P[:, :, 0]
        y = P[:, :, 1]
        xr = x * cos - y * sin
        yr = x * sin + y * cos
        P[:, :, 0] = xr
        P[:, :, 1] = yr

        out.append(P.reshape(N, 63))

    return np.vstack(out)

def main():
    df = pd.read_csv(DATA_CSV)
    X = df.drop(columns=["label"]).values.astype(np.float32)
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # ✅ AUGMENT ONLY TRAIN
    X_train_aug = augment_landmarks(
        X_train,
        copies=2,        # increases training data ~3x
        noise_std=0.02,  # tweak if needed
        scale_jitter=0.05,
        rot_deg=12
    )
    y_train_aug = np.repeat(y_train, 3)  # original + 2 copies = 3x

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(160, 80),
            activation="relu",
            solver="adam",
            max_iter=400,
            random_state=42
        ))
    ])

    model.fit(X_train_aug, y_train_aug)

    y_pred = model.predict(X_test)
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, MODEL_OUT)
    print(f"\n✅ Saved model: {MODEL_OUT}")

if __name__ == "__main__":
    main()
