# ═══════════════════════════════════════════════════════════
# drowsiness_detector.py
# Detects drowsiness from slow eye closure + head droop
# ═══════════════════════════════════════════════════════════

import numpy as np


class DrowsinessDetector:
    """
    Detects drowsiness by monitoring:
    1. EAR (Eye Aspect Ratio) trend — eyes closing slowly
    2. Head tilt angle — head drooping forward

    Drowsiness score 0-100:
    100 = fully alert
    0   = very drowsy
    """

    def __init__(self):
        self.ear_history   = []   # last 90 frames = 3 seconds
        self.tilt_history  = []
        self.alert_level   = "alert"

    def update(self, ear, head_tilt_angle):
        self.ear_history.append(ear)
        self.tilt_history.append(head_tilt_angle)

        # Keep last 3 seconds of data
        if len(self.ear_history) > 90:
            self.ear_history.pop(0)
            self.tilt_history.pop(0)

    def get_drowsiness_score(self):
        if len(self.ear_history) < 30:
            return 100  # not enough data yet

        recent_ear  = np.mean(self.ear_history[-30:])
        recent_tilt = np.mean(self.tilt_history[-30:])

        # Low EAR = eyes closing (normal EAR ~0.3)
        ear_score  = min(100, (recent_ear / 0.3) * 100)

        # High tilt = head drooping (normal tilt ~5-10 degrees)
        tilt_score = max(0, 100 - recent_tilt * 2)

        # EAR contributes 60%, head tilt 40%
        score = (ear_score * 0.6) + (tilt_score * 0.4)
        return round(score, 1)

    def get_alert_level(self):
        score = self.get_drowsiness_score()
        if score >= 80:
            self.alert_level = "alert"
            return "alert", "🟢 Fully Alert"
        elif score >= 60:
            self.alert_level = "tired"
            return "tired", "🟡 Getting Tired"
        elif score >= 40:
            self.alert_level = "drowsy"
            return "drowsy", "🟠 Drowsy — Warning!"
        else:
            self.alert_level = "very_drowsy"
            return "very_drowsy", "🔴 Very Drowsy — Take a Break!"

    def is_drowsy(self):
        return self.get_drowsiness_score() < 50
