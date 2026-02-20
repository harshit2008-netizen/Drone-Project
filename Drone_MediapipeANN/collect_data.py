import cv2
import csv
import time
import numpy as np
import mediapipe as mp

KEYMAP = {
    ord('0'): "NONE",
    ord('1'): "OPEN_PALM",
    ord('2'): "FIST",
    ord('3'): "PEACE",
    ord('4'): "LEFT",
    ord('5'): "RIGHT",
    ord('6'): "UP",
    ord('7'): "DOWN",
    ord('8'): "THUMB_UP",
    ord('9'): "THUMB_DOWN",
    ord('p'): "SHOOT",   # NEW
}

OUT_CSV = "gesture_data_clean.csv"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6,
)
draw = mp.solutions.drawing_utils

def landmarks_to_features(lm):
    """
    NORMALIZATION:
    - translate: subtract wrist
    - scale: divide by wrist->middle_mcp distance
    Output: 63 floats
    """
    wrist = np.array([lm[0].x, lm[0].y, lm[0].z], dtype=np.float32)
    pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    pts = pts - wrist

    middle_mcp = np.array([lm[9].x, lm[9].y, lm[9].z], dtype=np.float32)
    scale = np.linalg.norm(middle_mcp - wrist) + 1e-6
    pts = pts / scale

    return pts.flatten().tolist()

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ Camera open nahi ho raha")
        return

    # header if needed
    try:
        open(OUT_CSV, "r").close()
        exists = True
    except:
        exists = False

    with open(OUT_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow([f"f{i}" for i in range(63)] + ["label"])

        current_label = "NONE"
        last_write = 0.0
        write_interval = 0.10  # 10 samples/sec

        print("✅ Collector started")
        print("Keys: 0 NONE, 1 OPEN, 2 FIST, 3 PEACE, 4 LEFT, 5 RIGHT, 6 UP, 7 DOWN, 8 THUMB_UP, 9 THUMB_DOWN, p SHOOT")
        print("ESC to quit")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            detected = False
            feat = None

            if res.multi_hand_landmarks:
                detected = True
                hand = res.multi_hand_landmarks[0]
                draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                feat = landmarks_to_features(hand.landmark)

            cv2.putText(frame, f"Label: {current_label}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
            cv2.putText(frame, f"Hand: {'YES' if detected else 'NO'}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0) if detected else (0,0,255), 2)
            cv2.putText(frame, "Hold a label key to record samples", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            now = time.time()
            if detected and (now - last_write) >= write_interval:
                writer.writerow(feat + [current_label])
                last_write = now

            cv2.imshow("Collect Data (ANN)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:
                break
            if key in KEYMAP:
                current_label = KEYMAP[key]

    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print(f"✅ Saved dataset to {OUT_CSV}")

if __name__ == "__main__":
    main()
