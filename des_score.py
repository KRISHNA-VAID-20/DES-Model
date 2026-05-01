# ═══════════════════════════════════════════════════════════
# des_score.py
# DES Score Engine — combines all 4 component scores
# ═══════════════════════════════════════════════════════════

import time

# ── Weights (must sum to 1.0) ────────────────────────────────
EYE_WEIGHT         = 0.30
POSTURE_WEIGHT     = 0.30
SCREEN_TIME_WEIGHT = 0.20
DROWSINESS_WEIGHT  = 0.20

REFRESH_INTERVAL   = 30   # seconds


def calculate_screen_time_score(session_start):
    elapsed = (time.time() - session_start) / 60.0
    if elapsed < 20:
        return 100
    elif elapsed < 40:
        return round(100 - ((elapsed - 20) / 20) * 30, 1)
    elif elapsed < 60:
        return round(70  - ((elapsed - 40) / 20) * 30, 1)
    else:
        return max(10, round(40 - ((elapsed - 60) / 30) * 30, 1))


def calculate_DES_score(eye_score, posture_score,
                        screen_time_score, drowsiness_score):
    des = (
        EYE_WEIGHT         * eye_score         +
        POSTURE_WEIGHT     * posture_score      +
        SCREEN_TIME_WEIGHT * screen_time_score  +
        DROWSINESS_WEIGHT  * drowsiness_score
    )
    return round(des, 1)


def get_des_status(des_score):
    if des_score >= 80:
        return {
            "status":  "Healthy",
            "emoji":   "🟢",
            "color":   "green",
            "message": "Great! Your posture and eye health are good.",
            "alert":   False,
        }
    elif des_score >= 60:
        return {
            "status":  "Moderate",
            "emoji":   "🟡",
            "color":   "orange",
            "message": "Minor strain detected. Stay aware.",
            "alert":   False,
        }
    elif des_score >= 40:
        return {
            "status":  "Warning",
            "emoji":   "🟠",
            "color":   "darkorange",
            "message": "⚠️ Strain building! Fix posture and blink more.",
            "alert":   True,
        }
    else:
        return {
            "status":  "Critical",
            "emoji":   "🔴",
            "color":   "red",
            "message": "🚨 Take a break NOW! Rest your eyes and stretch.",
            "alert":   True,
        }


class DESScoreEngine:

    def __init__(self):
        self.session_start    = time.time()
        self.last_refresh     = time.time()
        self.history          = []   # (timestamp, des_score)

        self.eye_score         = 100
        self.posture_score     = 100
        self.screen_time_score = 100
        self.drowsiness_score  = 100
        self.des_score         = 100

    def should_refresh(self):
        return (time.time() - self.last_refresh) >= REFRESH_INTERVAL

    def update(self, eye_score, posture_score, drowsiness_score):
        self.eye_score         = eye_score
        self.posture_score     = posture_score
        self.drowsiness_score  = drowsiness_score
        self.screen_time_score = calculate_screen_time_score(
            self.session_start)

        if self.should_refresh():
            self.des_score = calculate_DES_score(
                self.eye_score,
                self.posture_score,
                self.screen_time_score,
                self.drowsiness_score,
            )
            self.history.append((time.time(), self.des_score))
            self.last_refresh = time.time()

        return self.des_score

    def reset_screen_time(self):
        self.session_start = time.time()
        print("[DES] Screen time reset — break registered.")

    def get_history_for_chart(self):
        if not self.history:
            return [], []
        now    = time.time()
        times  = [round((now - t) / 60, 1) for t, _ in self.history]
        scores = [s for _, s in self.history]
        return list(reversed(times)), list(reversed(scores))

    def get_session_duration_minutes(self):
        return round((time.time() - self.session_start) / 60, 1)
