# app.py
import cv2
from mediapipe_gesture import MediaPipeGesture
from router import CommandRouter

def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("❌ Camera open nahi ho raha")
        return

    detector = MediaPipeGesture()
    router = CommandRouter(
        arm_hold_sec=2.0,
        disarm_hold_sec=2.0,
    )

    last_event = "NONE"

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)

            gesture, conf, vis = detector.predict(frame)

            event = router.maybe_fire(gesture, conf)
            if event:
                last_event = event

            # HUD
            cv2.putText(vis, f"Mode: {router.status_text()}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 255, 0) if router.armed else (0, 0, 255), 2)

            cv2.putText(vis, f"Gesture: {gesture} ({conf:.2f})", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.putText(vis, f"Last: {last_event}", (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

            cv2.putText(vis, "ARM: THUMB_UP hold 2s | DISARM: THUMB_DOWN hold 2s", (10, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.putText(vis, "Commands only work when ARMED", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.putText(vis, "ESC/Q = Quit", (10, 175),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            cv2.imshow("Drone Gesture Control (MediaPipe + ARM/DISARM)", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break

    finally:
        detector.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
