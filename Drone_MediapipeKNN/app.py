import cv2
import time
import os

from knn_gesture import KNNGesture
from direction_detector import DirectionDetector

# ------------------ Dummy Drone Commands ------------------
def drone_cmd(cmd):
    print(f"[DRONE] {cmd}")

# ------------------ Shoot Manager ------------------
class ShootManager:
    def __init__(self, stable_frames=14, min_conf=0.85, cooldown=2.5, out_dir="shots"):
        self.stable_frames = stable_frames
        self.min_conf = min_conf
        self.cooldown = cooldown
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.hist = []
        self.last_time = 0.0

    def maybe_shoot(self, label, conf, frame):
        if label != "SHOOT" or conf < self.min_conf:
            self.hist.clear()
            return None

        self.hist.append(label)
        if len(self.hist) > self.stable_frames:
            self.hist.pop(0)

        if len(self.hist) < self.stable_frames:
            return None
        if any(x != "SHOOT" for x in self.hist):
            return None

        now = time.time()
        if now - self.last_time < self.cooldown:
            return None

        fname = os.path.join(self.out_dir, f"shot_{int(now*1000)}.jpg")
        cv2.imwrite(fname, frame)
        self.last_time = now
        self.hist.clear()
        return fname

# ------------------ Simple ARM/DISARM + Cooldown Router ------------------
class SimpleRouter:
    def __init__(self, arm_hold_sec=2.0, disarm_hold_sec=2.0):
        self.armed = False
        self.arm_hold_sec = arm_hold_sec
        self.disarm_hold_sec = disarm_hold_sec
        self._arm_start = None
        self._disarm_start = None

        self.last_cmd = None
        self.last_time = 0.0

        # per-command gating
        self.rules = {
            "TAKEOFF": {"min_conf": 0.80, "cooldown": 3.0},
            "LAND": {"min_conf": 0.80, "cooldown": 3.0},
            "FLIP": {"min_conf": 0.85, "cooldown": 4.0},
            "LEFT": {"min_conf": 0.70, "cooldown": 0.8},
            "RIGHT": {"min_conf": 0.70, "cooldown": 0.8},
            "UP": {"min_conf": 0.70, "cooldown": 0.8},
            "DOWN": {"min_conf": 0.70, "cooldown": 0.8},
        }

    def status_text(self):
        return "ARMED" if self.armed else "DISARMED"

    def update_arm_state(self, label, conf, now):
        if label == "THUMB_UP" and conf >= 0.75:
            if self._arm_start is None:
                self._arm_start = now
            if now - self._arm_start >= self.arm_hold_sec:
                self.armed = True
        else:
            self._arm_start = None

        if label == "THUMB_DOWN" and conf >= 0.75:
            if self._disarm_start is None:
                self._disarm_start = now
            if now - self._disarm_start >= self.disarm_hold_sec:
                self.armed = False
        else:
            self._disarm_start = None

    def maybe_fire(self, label, conf, now):
        if not self.armed:
            return None

        # Map semantic to commands
        if label == "OPEN_PALM":
            cmd = "TAKEOFF"
        elif label == "FIST":
            cmd = "LAND"
        elif label == "PEACE":
            cmd = "FLIP"
        elif label in ("LEFT","RIGHT","UP","DOWN"):
            cmd = label
        else:
            return None

        rule = self.rules.get(cmd, {"min_conf": 0.75, "cooldown": 1.0})
        if conf < rule["min_conf"]:
            return None

        if self.last_cmd == cmd and (now - self.last_time) < rule["cooldown"]:
            return None

        self.last_cmd = cmd
        self.last_time = now
        drone_cmd(cmd)
        return cmd

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ Camera open nahi ho raha")
        return

    knn = KNNGesture("gesture_knn.joblib")
    dir_det = DirectionDetector()
    router = SimpleRouter(arm_hold_sec=2.0, disarm_hold_sec=2.0)
    shooter = ShootManager()

    last_event = "NONE"
    last_shot = ""

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)

            # KNN semantic prediction (+ landmarks)
            ann_label, ann_conf, vis = knn.predict(frame)
            lm = knn.last_landmarks

            # Direction first (only if pointing gesture is present)
            if lm is not None:
                dlabel, dconf, vis = dir_det.predict(vis, lm)
            else:
                dlabel, dconf = "NONE", 0.0

            # Final label: direction has priority
            final_label = dlabel if dlabel != "NONE" else ann_label
            final_conf = dconf if dlabel != "NONE" else ann_conf

            now = time.time()

            # Update ARM/DISARM based on semantic (thumb) from KNN
            router.update_arm_state(ann_label, ann_conf, now)

            # Execute commands
            fired = router.maybe_fire(final_label, final_conf, now)
            if fired:
                last_event = fired

            # SHOOT only when armed (from semantic KNN only)
            if router.armed:
                shot = shooter.maybe_shoot(ann_label, ann_conf, frame)
                if shot:
                    last_shot = os.path.basename(shot)
                    last_event = "SHOT"
                    drone_cmd("PHOTO")

            # UI
            cv2.putText(vis, f"Mode: {router.status_text()}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0,255,0) if router.armed else (0,0,255), 2)
            cv2.putText(vis, f"DIR: {dlabel}({dconf:.2f}) | KNN: {ann_label}({ann_conf:.2f})", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
            cv2.putText(vis, f"FINAL: {final_label}({final_conf:.2f})  Last: {last_event}", (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)
            if last_shot:
                cv2.putText(vis, f"Saved: {last_shot}", (10, 125),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            cv2.putText(vis, "ARM: THUMB_UP hold 2s | DISARM: THUMB_DOWN hold 2s", (10, 155),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
            cv2.putText(vis, "Movement: point with index (direction detector)", (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
            cv2.putText(vis, "ESC/Q = Quit", (10, 205),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)

            cv2.imshow("Drone (Hybrid: Direction + KNN)", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):
                break

    finally:
        knn.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
