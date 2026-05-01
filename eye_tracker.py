# ═══════════════════════════════════════════════════════════
# eye_tracker.py
# Eye Aspect Ratio + Blink Detection + Gaze Detection
# ═══════════════════════════════════════════════════════════

import numpy as np
import time

LEFT_EYE   = [362, 385, 387, 263, 373, 380]
RIGHT_EYE  = [33,  160, 158, 133, 153, 144]
LEFT_IRIS  = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

EAR_THRESHOLD = 0.25
CONSEC_FRAMES = 2


def calculate_EAR(landmarks, eye_indices, w, h):
    pts = []
    for idx in eye_indices:
        lm = landmarks[idx]
        pts.append(np.array([lm.x * w, lm.y * h]))
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    if C == 0:
        return 0.0
    return round((A + B) / (2.0 * C), 4)


def calculate_gaze(landmarks, eye_indices, iris_indices, w, h):
    eye_left  = np.array([landmarks[eye_indices[0]].x * w,
                           landmarks[eye_indices[0]].y * h])
    eye_right = np.array([landmarks[eye_indices[3]].x * w,
                           landmarks[eye_indices[3]].y * h])
    iris_pts  = np.array([[landmarks[i].x * w,
                            landmarks[i].y * h]
                           for i in iris_indices])
    iris_center = iris_pts.mean(axis=0)
    eye_width   = np.linalg.norm(eye_right - eye_left)
    gaze_ratio  = (iris_center[0] - eye_left[0]) / (eye_width + 1e-6)
    return round(float(gaze_ratio), 3)


class BlinkTracker:

    def __init__(self):
        self.blink_count   = 0
        self.frame_counter = 0
        self.blink_times   = []
        self.baseline_rate = None
        self.gaze_history  = []

    def update(self, ear, gaze_ratio, timestamp):
        blink_detected = False
        if ear < EAR_THRESHOLD:
            self.frame_counter += 1
        else:
            if self.frame_counter >= CONSEC_FRAMES:
                self.blink_count += 1
                self.blink_times.append(timestamp)
                blink_detected = True
            self.frame_counter = 0
        self.gaze_history.append(gaze_ratio)
        if len(self.gaze_history) > 90:
            self.gaze_history.pop(0)
        return blink_detected

    def get_blink_rate(self, window_seconds=60):
        now    = time.time()
        recent = [t for t in self.blink_times if now - t <= window_seconds]
        return len(recent) / (window_seconds / 60.0)

    def get_blink_score(self, blink_rate):
        if self.baseline_rate:
            ratio = blink_rate / max(self.baseline_rate, 1)
            return min(100, round(ratio * 100, 1))
        if blink_rate >= 15:   return 100
        elif blink_rate >= 12: return 85
        elif blink_rate >= 9:  return 65
        elif blink_rate >= 6:  return 40
        elif blink_rate >= 3:  return 20
        else:                  return 5

    def get_gaze_score(self):
        if not self.gaze_history:
            return 100
        avg_gaze  = np.mean(self.gaze_history[-30:])
        deviation = abs(avg_gaze - 0.5)
        if deviation < 0.1:   return 100
        elif deviation < 0.2: return 75
        elif deviation < 0.3: return 50
        else:                 return 25

    def calculate_eye_score(self, blink_rate):
        return round(
            self.get_blink_score(blink_rate) * 0.5 +
            self.get_gaze_score()            * 0.5, 1)

    def set_baseline(self, rate):
        self.baseline_rate = rate
        print(f"[Eye] Baseline blink rate: {rate:.1f} blinks/min")
