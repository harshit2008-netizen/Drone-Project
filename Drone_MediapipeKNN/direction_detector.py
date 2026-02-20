# direction_detector.py
import cv2
import math

class DirectionDetector:
    """
    Uses MediaPipe landmarks (21 points) to detect LEFT/RIGHT/UP/DOWN
    from pointing gesture (index finger up, other fingers down-ish).

    Returns (direction_label, confidence, vis_frame)
      - direction_label in {"LEFT","RIGHT","UP","DOWN","NONE"}
    """

    def __init__(self, smooth_alpha=0.6):
        self.prev_vx = 0.0
        self.prev_vy = 0.0
        self.alpha = smooth_alpha

    def _is_up(self, lm, tip, pip):
        return lm[tip].y < lm[pip].y

    def _norm(self, vx, vy):
        return math.sqrt(vx*vx + vy*vy) + 1e-9

    def predict(self, frame_bgr, lm):
        """
        frame_bgr: current image to draw arrow on
        lm: list of 21 mediapipe landmarks (hand.landmark)
        """
        vis = frame_bgr

        index_up  = self._is_up(lm, 8, 6)
        middle_up = self._is_up(lm, 12, 10)
        ring_up   = self._is_up(lm, 16, 14)
        pinky_up  = self._is_up(lm, 20, 18)

        # Require "pointing": index up, others not up (strict)
        if not (index_up and (not middle_up) and (not ring_up) and (not pinky_up)):
            return "NONE", 0.0, vis

        base = lm[5]  # index MCP
        tip  = lm[8]  # index tip

        vx = tip.x - base.x
        vy = tip.y - base.y
        mag = self._norm(vx, vy)
        vx /= mag
        vy /= mag

        # smooth vector
        vx = self.alpha * self.prev_vx + (1 - self.alpha) * vx
        vy = self.alpha * self.prev_vy + (1 - self.alpha) * vy
        self.prev_vx, self.prev_vy = vx, vy

        # draw arrow (debug)
        cv2.arrowedLine(
            vis,
            (int(base.x * vis.shape[1]), int(base.y * vis.shape[0])),
            (int(tip.x  * vis.shape[1]), int(tip.y  * vis.shape[0])),
            (255, 0, 0),
            2
        )

        # dead zone
        if abs(vx) < 0.20 and abs(vy) < 0.20:
            return "NONE", 0.0, vis

        # dominant axis decision
        if abs(vx) > abs(vy):
            if vx > 0.25:
                return "RIGHT", 0.90, vis
            if vx < -0.25:
                return "LEFT", 0.90, vis
        else:
            # vy: down positive, up negative
            if vy < -0.20:
                return "UP", 0.90, vis
            if vy > 0.20:
                return "DOWN", 0.90, vis

        return "NONE", 0.0, vis
