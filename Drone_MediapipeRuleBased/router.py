# router.py
import time
from drone_dummy import takeoff, land, move_left, move_right, move_up, move_down, flip, emergency_stop

GESTURE_TO_ACTION = {
    "OPEN_PALM": ("TAKEOFF", takeoff),
    "FIST": ("LAND", land),
    "LEFT": ("LEFT", move_left),
    "RIGHT": ("RIGHT", move_right),
    "UP": ("UP", move_up),
    "DOWN": ("DOWN", move_down),
    "PEACE": ("FLIP", flip),
}

# How strict each command should be
CMD_RULES = {
    "TAKEOFF": {"stable_frames": 15, "cooldown": 3.0, "min_conf": 0.90},
    "LAND":    {"stable_frames": 15, "cooldown": 3.0, "min_conf": 0.90},
    "FLIP":    {"stable_frames": 18, "cooldown": 4.0, "min_conf": 0.92},

    # movement
    "LEFT":  {"stable_frames": 8, "cooldown": 0.8, "min_conf": 0.80},
    "RIGHT": {"stable_frames": 8, "cooldown": 0.8, "min_conf": 0.80},
    "UP":    {"stable_frames": 8, "cooldown": 0.8, "min_conf": 0.80},
    "DOWN":  {"stable_frames": 8, "cooldown": 0.8, "min_conf": 0.80},
}

class CommandRouter:
    def __init__(self, arm_hold_sec=2.0, disarm_hold_sec=2.0):
        self.armed = False

        self.hist = []                 # history for stability
        self.last_cmd_time = {}        # per-command cooldown
        self.hold_gesture = None
        self.hold_start = None

        self.arm_hold_sec = arm_hold_sec
        self.disarm_hold_sec = disarm_hold_sec

    def _now(self):
        return time.time()

    def _reset_history(self):
        self.hist.clear()

    def _push_history(self, g, max_len):
        self.hist.append(g)
        if len(self.hist) > max_len:
            self.hist.pop(0)

    def _stable_for(self, g, n):
        if len(self.hist) < n:
            return False
        return all(x == g for x in self.hist[-n:])

    def _cooldown_ok(self, cmd_name, cooldown):
        t = self.last_cmd_time.get(cmd_name, 0.0)
        return (self._now() - t) >= cooldown

    def _mark_fired(self, cmd_name):
        self.last_cmd_time[cmd_name] = self._now()

    def _hold_seconds(self, gesture):
        now = self._now()
        if self.hold_gesture != gesture:
            self.hold_gesture = gesture
            self.hold_start = now
            return 0.0
        return now - (self.hold_start or now)

    def maybe_fire(self, gesture, conf):
        # If NONE / low conf: reset stability to avoid accidental repeats
        if gesture == "NONE" or conf < 0.50:
            self._reset_history()
            self.hold_gesture = None
            self.hold_start = None
            return None

        # ARM / DISARM (always allowed)
        if gesture == "THUMB_UP":
            held = self._hold_seconds("THUMB_UP")
            if (not self.armed) and held >= self.arm_hold_sec:
                self.armed = True
                self._reset_history()
                self._mark_fired("ARM")
                return "ARMED"
            return None

        if gesture == "THUMB_DOWN":
            held = self._hold_seconds("THUMB_DOWN")
            if self.armed and held >= self.disarm_hold_sec:
                self.armed = False
                self._reset_history()
                self._mark_fired("DISARM")
                return "DISARMED"
            return None

        # other gestures cancel hold
        self.hold_gesture = None
        self.hold_start = None

        # Safety gate
        if not self.armed:
            return None

        # must be known gesture
        if gesture not in GESTURE_TO_ACTION:
            return None

        cmd_name, fn = GESTURE_TO_ACTION[gesture]
        rules = CMD_RULES.get(cmd_name, {"stable_frames": 10, "cooldown": 1.0, "min_conf": 0.85})

        # push history with max needed frames
        self._push_history(gesture, max_len=rules["stable_frames"])

        # strict confidence
        if conf < rules["min_conf"]:
            return None

        # stability
        if not self._stable_for(gesture, rules["stable_frames"]):
            return None

        # cooldown
        if not self._cooldown_ok(cmd_name, rules["cooldown"]):
            return None

        fn()
        self._mark_fired(cmd_name)
        self._reset_history()  # reset so it doesn't fire repeatedly
        return cmd_name

    def status_text(self):
        return "ARMED" if self.armed else "DISARMED"
