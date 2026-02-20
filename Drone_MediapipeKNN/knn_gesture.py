import cv2
import numpy as np
import mediapipe as mp
import joblib

class KNNGesture:
    def __init__(self, model_path="gesture_knn.joblib"):
        pack = joblib.load(model_path)
        self.scaler = pack["scaler"]
        self.model = pack["model"]
        self.classes = pack.get("classes", None)

        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.draw = mp.solutions.drawing_utils

        self.last_landmarks = None

    def _features(self, lm):
        # Must match how your CSV was created:
        # wrist-centered + scale normalization (x,y only)
        wrist = lm[0]
        pts = []
        for i in range(21):
            pts.append(lm[i].x - wrist.x)
            pts.append(lm[i].y - wrist.y)

        pts = np.array(pts, dtype=np.float32)
        max_dist = np.max(np.sqrt(pts[0::2]**2 + pts[1::2]**2))
        if max_dist < 1e-6:
            max_dist = 1.0
        pts = pts / max_dist
        return pts.reshape(1, -1)

    def predict(self, frame_bgr):
        vis = frame_bgr.copy()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks:
            self.last_landmarks = None
            return "NONE", 0.0, vis

        hand = res.multi_hand_landmarks[0]
        self.draw.draw_landmarks(vis, hand, self.mp_hands.HAND_CONNECTIONS)
        self.last_landmarks = hand.landmark

        X = self._features(hand.landmark)
        Xs = self.scaler.transform(X)

        probs = self.model.predict_proba(Xs)[0]
        idx = int(np.argmax(probs))
        label = self.model.classes_[idx]
        conf = float(probs[idx])

        return label, conf, vis

    def close(self):
        self.hands.close()
