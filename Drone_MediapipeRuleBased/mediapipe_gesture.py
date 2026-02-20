import cv2
import mediapipe as mp
import math

class MediaPipeGesture:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.draw = mp.solutions.drawing_utils

        # simple smoothing for direction vector
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.alpha = 0.6  # higher = smoother

    def _is_up(self, lm, tip, pip):
        # In image coords: smaller y is "up"
        return lm[tip].y < lm[pip].y

    def _dist(self, a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    def _unit_vec(self, a, b):
        vx = b.x - a.x
        vy = b.y - a.y
        mag = math.sqrt(vx*vx + vy*vy) + 1e-9
        return vx/mag, vy/mag

    def predict(self, frame_bgr):
        vis = frame_bgr.copy()
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.hands.process(rgb)

        if not res.multi_hand_landmarks:
            return "NONE", 0.0, vis

        hand = res.multi_hand_landmarks[0]
        self.draw.draw_landmarks(vis, hand, self.mp_hands.HAND_CONNECTIONS)
        lm = hand.landmark

        # finger states
        index_up  = self._is_up(lm, 8, 6)
        middle_up = self._is_up(lm, 12, 10)
        ring_up   = self._is_up(lm, 16, 14)
        pinky_up  = self._is_up(lm, 20, 18)
        up_count = sum([index_up, middle_up, ring_up, pinky_up])

        # --- Thumb extended check (more robust than y-only) ---
        # If thumb tip is far from palm center compared to folded thumb
        wrist = lm[0]
        thumb_tip = lm[4]
        thumb_ip  = lm[3]
        index_mcp = lm[5]
        palm_scale = self._dist(wrist, index_mcp) + 1e-9  # scale for normalization

        thumb_extended = (self._dist(thumb_tip, wrist) / palm_scale) > 1.2

        # Thumb direction (up/down) using y relative to wrist, only when thumb is extended
        thumb_up = thumb_extended and (thumb_tip.y < wrist.y - 0.05)
        thumb_down = thumb_extended and (thumb_tip.y > wrist.y + 0.05)

        # --- Strong poses first (avoid misclassifying as fist) ---
        # OPEN PALM: all 4 fingers up + thumb extended
        if up_count == 4 and thumb_extended:
            return "OPEN_PALM", 0.95, vis

        # FIST: all 4 down AND thumb not extended much
        if up_count == 0 and (not thumb_extended):
            return "FIST", 0.95, vis

        # PEACE: index+middle up, others down
        if index_up and middle_up and (not ring_up) and (not pinky_up):
            return "PEACE", 0.90, vis

        # --- ARM/DISARM gestures (make them strict to avoid false triggers) ---
        # THUMB_UP: thumb up, other fingers mostly down
        if thumb_up and up_count <= 1:
            return "THUMB_UP", 0.85, vis

        # THUMB_DOWN: thumb down, other fingers mostly down
        if thumb_down and up_count <= 1:
            return "THUMB_DOWN", 0.85, vis

        # --- Direction: ONLY index up (like pointing) ---
        if index_up and (not middle_up) and (not ring_up) and (not pinky_up):
            base = lm[5]
            tip = lm[8]

            vx, vy = self._unit_vec(base, tip)

            # Smooth it to reduce jitter
            vx = self.alpha * self.prev_vx + (1 - self.alpha) * vx
            vy = self.alpha * self.prev_vy + (1 - self.alpha) * vy
            self.prev_vx, self.prev_vy = vx, vy

            # Debug arrow
            cv2.arrowedLine(
                vis,
                (int(base.x * vis.shape[1]), int(base.y * vis.shape[0])),
                (int(tip.x * vis.shape[1]), int(tip.y * vis.shape[0])),
                (255, 0, 0),
                2
            )

            # Dead-zone: if not enough direction, treat as POINT
            if abs(vx) < 0.18 and abs(vy) < 0.18:
                return "POINT", 0.60, vis

            # dominant axis
            if abs(vx) > abs(vy):
                if vx > 0.22:
                    return "RIGHT", 0.85, vis
                if vx < -0.22:
                    return "LEFT", 0.85, vis
            else:
                # vy negative = UP
                if vy < -0.18:
                    return "UP", 0.85, vis
                if vy > 0.18:
                    return "DOWN", 0.85, vis

            return "POINT", 0.60, vis

        return "NONE", 0.20, vis

    def close(self):
        self.hands.close()
