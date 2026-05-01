# ═══════════════════════════════════════════════════════════
# smart_break_predictor.py
# Predicts when DES score will drop BEFORE it happens
# Uses linear regression on score history
# ═══════════════════════════════════════════════════════════

import numpy as np


class SmartBreakPredictor:
    """
    Proactive break predictor.

    Instead of alerting AFTER score drops,
    this predicts WHEN score will drop and
    warns you BEFORE strain occurs.

    Uses linear regression on last 10 DES scores
    to predict future score trend.
    """

    def __init__(self, warning_threshold=60):
        self.score_history      = []
        self.warning_threshold  = warning_threshold

    def update(self, des_score):
        self.score_history.append(des_score)
        # Keep last 20 scores
        if len(self.score_history) > 20:
            self.score_history.pop(0)

    def predict_minutes_to_warning(self):
        """
        Returns minutes until DES hits warning threshold.
        Returns None if score is stable or improving.
        """
        if len(self.score_history) < 5:
            return None

        recent = self.score_history[-10:]
        x      = np.arange(len(recent), dtype=np.float32)
        slope, intercept = np.polyfit(x, recent, 1)

        # If trend is flat or going up — no warning needed
        if slope >= 0:
            return None

        current = recent[-1]
        if current <= self.warning_threshold:
            return 0  # already at warning

        # intervals_left = how many more 30-second intervals until threshold
        intervals_left = (current - self.warning_threshold) / abs(slope)
        minutes_left   = intervals_left * 0.5  # each interval = 30 seconds

        return round(minutes_left, 1)

    def get_recommendation(self):
        """
        Returns (should_alert, message) based on trend prediction.
        """
        minutes = self.predict_minutes_to_warning()

        if minutes is None:
            return False, "✅ Score is stable — keep going!"
        elif minutes == 0:
            return True, "🔴 Score already in warning zone — take a break!"
        elif minutes <= 3:
            return True,  f"🟠 Score will drop in ~{minutes} min — prepare for a break!"
        elif minutes <= 7:
            return True,  f"🟡 Score trending down — break in ~{minutes} min"
        else:
            return False, f"📊 Score will be fine for ~{minutes} more min"

    def get_trend_direction(self):
        if len(self.score_history) < 3:
            return "stable"
        recent = self.score_history[-5:]
        slope, _ = np.polyfit(range(len(recent)), recent, 1)
        if slope > 1:    return "improving ↗"
        elif slope < -1: return "declining ↘"
        else:            return "stable →"
