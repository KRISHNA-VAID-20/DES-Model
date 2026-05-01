# ═══════════════════════════════════════════════════════════
# app.py — Main Streamlit Web Dashboard (OPTIMIZED)
# Migrated to MediaPipe Tasks API (mediapipe >= 0.10.30)
# Run: streamlit run app.py
# ═══════════════════════════════════════════════════════════

import cv2
import time
import os
import numpy as np
import streamlit as st
import mediapipe as mp
import pandas as pd

from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker, FaceLandmarkerOptions,
    PoseLandmarker, PoseLandmarkerOptions,
    RunningMode,
)


from eye_tracker           import (BlinkTracker, calculate_EAR,
                                    calculate_gaze,
                                    LEFT_EYE, RIGHT_EYE,
                                    LEFT_IRIS, RIGHT_IRIS)
from posture_tracker       import PostureTracker, extract_posture_features
from des_score             import DESScoreEngine, get_des_status
from drowsiness_detector   import DrowsinessDetector
from smart_break_predictor import SmartBreakPredictor

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="DES Score System",
    page_icon="🖥️",
    layout="wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Keyframes ── */
@keyframes gentleBg {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position: 200% center; }
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes progressFlow {
    0%   { background-position: 0% center; }
    100% { background-position: 200% center; }
}
@keyframes float {
    0%, 100% { transform: translateY(0); }
    50%      { transform: translateY(-3px); }
}

/* ── Global ── */
* { box-sizing: border-box; }

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #f8faff 0%, #eef6ff 30%, #f3f0ff 60%, #fef8f4 100%) !important;
    background-size: 300% 300% !important;
    animation: gentleBg 30s ease infinite !important;
}
[data-testid="stSidebar"] {
    background: #ffffff !important;
    border-right: 1px solid #e8e5f0 !important;
    box-shadow: 4px 0 24px rgba(0,0,0,0.03) !important;
}
[data-testid="stSidebar"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 4px;
    background: linear-gradient(90deg, #818cf8, #38bdf8, #34d399, #fb923c);
    border-radius: 0 0 4px 4px;
}
[data-testid="stHeader"] {
    background: rgba(248,250,255,0.85) !important;
    backdrop-filter: blur(12px) !important;
}
body, p, div, span, label {
    color: #334155 !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Main Title ── */
.main-title {
    font-family: 'Outfit', sans-serif !important;
    font-size: 2.4rem !important;
    font-weight: 900 !important;
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 25%, #ec4899 50%, #f97316 75%, #6366f1 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    text-align: center;
    padding: 16px 0 8px;
    animation: shimmer 5s linear infinite;
    letter-spacing: -0.5px;
}
.subtitle {
    text-align: center;
    color: #94a3b8 !important;
    font-size: 0.82rem !important;
    letter-spacing: 3px;
    text-transform: uppercase;
    font-weight: 600;
    margin-bottom: 8px;
}

/* ── Metric Cards ── */
[data-testid="metric-container"] {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 18px !important;
    padding: 20px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 4px 16px rgba(99,102,241,0.04) !important;
    transition: all 0.3s cubic-bezier(0.4,0,0.2,1) !important;
    animation: fadeIn 0.5s ease-out !important;
}
[data-testid="metric-container"]:hover {
    border-color: #c7d2fe !important;
    box-shadow: 0 4px 24px rgba(99,102,241,0.1), 0 1px 3px rgba(0,0,0,0.04) !important;
    transform: translateY(-3px) !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Outfit', sans-serif !important;
    font-size: 30px !important;
    font-weight: 800 !important;
    color: #4f46e5 !important;
}
[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
    font-size: 11px !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
    font-weight: 600 !important;
}

/* ── Buttons ── */
[data-testid="stButton"] button {
    background: linear-gradient(135deg, #818cf8 0%, #60a5fa 50%, #38bdf8 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 14px !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    padding: 13px 22px !important;
    letter-spacing: 0.3px !important;
    transition: all 0.3s cubic-bezier(0.4,0,0.2,1) !important;
    box-shadow: 0 3px 12px rgba(96,165,250,0.25) !important;
}
[data-testid="stButton"] button:hover {
    transform: translateY(-2px) scale(1.02) !important;
    box-shadow: 0 6px 20px rgba(96,165,250,0.35) !important;
}
[data-testid="stButton"] button:active {
    transform: translateY(0) scale(0.98) !important;
}

/* ── Progress Bar ── */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #818cf8, #60a5fa, #38bdf8, #34d399) !important;
    background-size: 200% 100% !important;
    animation: progressFlow 2.5s linear infinite !important;
    border-radius: 10px !important;
    height: 8px !important;
}
[data-testid="stProgress"] {
    background: #eef2ff !important;
    border-radius: 10px !important;
    height: 8px !important;
    overflow: hidden !important;
}

/* ── Alert boxes ── */
[data-testid="stAlert"] {
    border-radius: 14px !important;
    border: none !important;
}
.stSuccess {
    background: #ecfdf5 !important;
    border-left: 4px solid #34d399 !important;
    color: #065f46 !important;
    border-radius: 14px !important;
}
.stError {
    background: #fef2f2 !important;
    border-left: 4px solid #f87171 !important;
    color: #991b1b !important;
    border-radius: 14px !important;
}
.stInfo {
    background: #eff6ff !important;
    border-left: 4px solid #60a5fa !important;
    color: #1e40af !important;
    border-radius: 14px !important;
}
.stWarning {
    background: #fffbeb !important;
    border-left: 4px solid #fbbf24 !important;
    color: #92400e !important;
    border-radius: 14px !important;
}

/* ── Sidebar ── */
[data-testid="stSidebarContent"] {
    color: #475569 !important;
}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    color: #1e293b !important;
    -webkit-text-fill-color: #1e293b !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
}

/* ── Subheaders ── */
h2, h3 {
    font-family: 'Outfit', sans-serif !important;
    color: #1e293b !important;
    font-weight: 700 !important;
    letter-spacing: -0.3px !important;
}

/* ── Line chart ── */
[data-testid="stVegaLiteChart"] {
    background: #ffffff !important;
    border-radius: 18px !important;
    border: 1px solid #e2e8f0 !important;
    padding: 16px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04) !important;
    transition: all 0.3s ease !important;
}
[data-testid="stVegaLiteChart"]:hover {
    border-color: #c7d2fe !important;
    box-shadow: 0 4px 16px rgba(99,102,241,0.06) !important;
}

/* ── Divider ── */
hr {
    border: none !important;
    height: 1px !important;
    background: linear-gradient(90deg, transparent, #c7d2fe, #bae6fd, transparent) !important;
    margin: 20px 0 !important;
}

/* ── Image (webcam) ── */
[data-testid="stImage"] img {
    border-radius: 18px !important;
    border: 2px solid #e2e8f0 !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.06) !important;
    transition: all 0.3s ease !important;
}
[data-testid="stImage"] img:hover {
    box-shadow: 0 8px 30px rgba(99,102,241,0.1) !important;
    border-color: #c7d2fe !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #f8fafc; }
::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #a5b4fc, #93c5fd);
    border-radius: 10px;
}

/* ── Markdown table in sidebar ── */
[data-testid="stSidebar"] table {
    border-collapse: separate !important;
    border-spacing: 0 3px !important;
}
[data-testid="stSidebar"] th {
    background: #f1f5f9 !important;
    color: #475569 !important;
    padding: 8px 12px !important;
    border-radius: 8px 8px 0 0 !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] td {
    background: #f8fafc !important;
    color: #334155 !important;
    padding: 6px 12px !important;
}

/* ── Code blocks in sidebar ── */
[data-testid="stSidebar"] code {
    color: #4f46e5 !important;
    background: #eef2ff !important;
}
[data-testid="stSidebar"] pre {
    background: #f8fafc !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 12px !important;
}

/* ── Bold text ── */
strong, b {
    color: #1e293b !important;
}
</style>
""", unsafe_allow_html=True)

# ── MediaPipe Tasks Setup ─────────────────────────────────────
# Resolve model paths relative to this script
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_FACE_MODEL = os.path.join(_SCRIPT_DIR, "face_landmarker.task")
_POSE_MODEL = os.path.join(_SCRIPT_DIR, "pose_landmarker.task")


# ── Landmark wrapper ──────────────────────────────────────────
# The old mp.solutions API returned landmarks with .x/.y/.z
# directly.  The Tasks API returns the same NormalizedLandmark
# objects, so eye_tracker.py / posture_tracker.py keep working
# unchanged.


# ── Session State ─────────────────────────────────────────────
def init_state():
    if "blink_tracker"   not in st.session_state:
        st.session_state.blink_tracker   = BlinkTracker()
    if "posture_tracker" not in st.session_state:
        st.session_state.posture_tracker = PostureTracker()
    if "des_engine"      not in st.session_state:
        st.session_state.des_engine      = DESScoreEngine()
    if "drowsiness"      not in st.session_state:
        st.session_state.drowsiness      = DrowsinessDetector()
    if "predictor"       not in st.session_state:
        st.session_state.predictor       = SmartBreakPredictor()
    if "calibrated"      not in st.session_state:
        st.session_state.calibrated      = False
    if "running"         not in st.session_state:
        st.session_state.running         = False
    if "calib_blinks"    not in st.session_state:
        st.session_state.calib_blinks    = []
    if "calib_angles"    not in st.session_state:
        st.session_state.calib_angles    = []
    if "calib_start"     not in st.session_state:
        st.session_state.calib_start     = None

init_state()

bt  = st.session_state.blink_tracker
pt  = st.session_state.posture_tracker
de  = st.session_state.des_engine
dd  = st.session_state.drowsiness
sbp = st.session_state.predictor

# ── Header ────────────────────────────────────────────────────
st.markdown(
    '<div class="main-title">🖥️ DES Score System — '
    'Digital Eye-Strain & Posture Monitor</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">NHCE &nbsp;|&nbsp; Department of AI &amp; ML &nbsp;|&nbsp; '
    '24AIM48 Mini Project</div>',
    unsafe_allow_html=True
)
st.markdown("---")

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Controls")

    if st.button("▶️ Start Monitoring", use_container_width=True):
        st.session_state.running     = True
        st.session_state.calib_start = time.time()

    if st.button("⏹️ Stop Monitoring", use_container_width=True):
        st.session_state.running = False

    if st.button("☕ I Took a Break", use_container_width=True):
        de.reset_screen_time()
        st.success("✅ Screen time reset!")

    if st.button("🔄 Reset Everything", use_container_width=True):
        for key in ["blink_tracker", "posture_tracker", "des_engine",
                    "drowsiness", "predictor", "calibrated",
                    "calib_blinks", "calib_angles", "calib_start",
                    "running"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

    st.markdown("---")
    st.markdown("### 📖 DES Score Formula")
    st.markdown("""
    ```
    DES = 0.30 x Eye Score
        + 0.30 x Posture Score
        + 0.20 x Screen Time
        + 0.20 x Drowsiness
    ```
    | Score | Status |
    |-------|--------|
    | 80-100 | Healthy |
    | 60-79  | Moderate |
    | 40-59  | Warning |
    | 0-39   | Critical |
    """)

    st.markdown("---")
    if st.session_state.calibrated:
        st.success("Calibration Complete!")
    else:
        st.info("Calibration needed (2 min)")

# ── Main Layout ───────────────────────────────────────────────
col_cam, col_right = st.columns([1, 1])

with col_cam:
    st.subheader("📷 Live Webcam Feed")
    cam_ph = st.empty()

with col_right:
    st.subheader("📊 Live DES Score")
    des_ph   = st.empty()
    comp_ph  = st.empty()
    trend_ph = st.empty()

st.markdown("---")
chart_ph   = st.empty()
predict_ph = st.empty()


# ── Frame Processing ──────────────────────────────────────────
def process_frame(frame, face_result, pose_result):
    h, w  = frame.shape[:2]

    eye_score        = bt.calculate_eye_score(bt.get_blink_rate())
    posture_score    = 100
    posture_class    = "good"
    ear_val          = 0.0
    neck_angle       = 0.0
    gaze_ratio       = 0.5
    drowsiness_score = dd.get_drowsiness_score()

    # ── Eye Processing ────────────────────────────────────────
    if face_result and face_result.face_landmarks:
        lms   = face_result.face_landmarks[0]   # list of NormalizedLandmark
        total = len(lms)

        l_ear   = calculate_EAR(lms, LEFT_EYE,  w, h)
        r_ear   = calculate_EAR(lms, RIGHT_EYE, w, h)
        ear_val = (l_ear + r_ear) / 2.0

        # Only use gaze if iris landmarks available
        if total > 477:
            try:
                l_gaze     = calculate_gaze(lms, LEFT_EYE,
                                             LEFT_IRIS,  w, h)
                r_gaze     = calculate_gaze(lms, RIGHT_EYE,
                                             RIGHT_IRIS, w, h)
                gaze_ratio = (l_gaze + r_gaze) / 2.0
            except Exception:
                gaze_ratio = 0.5
        else:
            gaze_ratio = 0.5

        bt.update(ear_val, gaze_ratio, time.time())
        blink_rate       = bt.get_blink_rate()
        eye_score        = bt.calculate_eye_score(blink_rate)
        dd.update(ear_val, neck_angle)
        drowsiness_score = dd.get_drowsiness_score()

        for idx in LEFT_EYE + RIGHT_EYE:
            if idx < total:
                lm = lms[idx]
                cv2.circle(frame,
                           (int(lm.x * w), int(lm.y * h)),
                           2, (0, 255, 0), -1)

    # ── Posture Processing ────────────────────────────────────
    if pose_result and pose_result.pose_landmarks:
        plms = pose_result.pose_landmarks[0]  # list of NormalizedLandmark
        try:
            neck_angle, shoulder_slope, torso_lean = \
                extract_posture_features(plms, w, h)

            posture_class = pt.classify(
                neck_angle, shoulder_slope, torso_lean)
            posture_score = pt.calculate_posture_score(posture_class)

            color = (0, 255, 0)   if posture_class == "good"    else \
                    (0, 165, 255) if posture_class == "moderate" else \
                    (0, 0, 255)

            cv2.putText(frame, f"Neck:{neck_angle:.0f}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 0), 2)
            cv2.putText(frame, f"Posture:{posture_class.upper()}",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, color, 2)
            cv2.putText(frame, f"EAR:{ear_val:.2f}",
                        (10, 75), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)

            # Draw pose landmarks manually
            for lm in plms:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, (245, 117, 66), -1)

        except Exception:
            pass

    return (frame, eye_score, posture_score,
            posture_class, neck_angle, ear_val, drowsiness_score)


# ── Main Monitoring Loop ──────────────────────────────────────
if st.session_state.running:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("Cannot open webcam. Close other apps using camera.")
    else:
        # Lower resolution = faster!
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 15)

        # ── Create MediaPipe Task landmarkers ─────────────────
        face_options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_FACE_MODEL),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.8,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        pose_options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_POSE_MODEL),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.8,
        )

        face_landmarker = FaceLandmarker.create_from_options(face_options)
        pose_landmarker = PoseLandmarker.create_from_options(pose_options)

        st.toast("Webcam connected! Monitoring started.")
        CALIB_SECS  = 120
        frame_count = 0
        start_ms    = int(time.time() * 1000)

        while st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                st.error("Lost webcam feed.")
                break

            frame        = cv2.flip(frame, 1)
            frame_count += 1

            # Process every 2nd frame for smooth performance
            if frame_count % 2 != 0:
                continue

            # Convert to mp.Image for the Tasks API
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )
            timestamp_ms = int(time.time() * 1000) - start_ms

            # Run face and pose detection
            try:
                face_result = face_landmarker.detect_for_video(
                    mp_image, timestamp_ms)
            except Exception:
                face_result = None

            try:
                pose_result = pose_landmarker.detect_for_video(
                    mp_image, timestamp_ms)
            except Exception:
                pose_result = None

            (processed, eye_score, posture_score,
             posture_class, neck_angle,
             ear_val, drowsiness_score) = process_frame(
                 frame, face_result, pose_result)

            # ── Calibration ───────────────────────────────────
            elapsed = time.time() - st.session_state.calib_start
            if elapsed < CALIB_SECS and not st.session_state.calibrated:
                pct = int((elapsed / CALIB_SECS) * 100)
                cv2.putText(
                    processed,
                    f"CALIBRATING {pct}% - Sit normally",
                    (10, processed.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 165, 255), 2
                )
                st.session_state.calib_blinks.append(
                    bt.get_blink_rate())
                if neck_angle > 0:
                    st.session_state.calib_angles.append(neck_angle)

            elif not st.session_state.calibrated:
                b_list         = st.session_state.calib_blinks
                a_list         = st.session_state.calib_angles
                baseline_blink = np.mean(b_list) if b_list else 15.0
                baseline_neck  = np.mean(a_list) if a_list else 8.0
                bt.set_baseline(baseline_blink)
                pt.set_baseline(baseline_neck)
                st.session_state.calibrated = True
                st.toast("Calibration complete! Baselines set.")

            # ── DES Score Update ──────────────────────────────
            des    = de.update(eye_score, posture_score,
                               drowsiness_score)
            sbp.update(des)
            status = get_des_status(des)

            # ── Webcam Display ────────────────────────────────
            display_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            cam_ph.image(display_rgb, channels="RGB", width=600)

            # ── DES Score Display ─────────────────────────────
            with des_ph.container():
                st.metric(
                    label=f"{status['emoji']} DES Score",
                    value=f"{des} / 100",
                )
                st.progress(int(des))
                if status["alert"]:
                    st.error(status["message"])
                else:
                    st.success(status["message"])

            # ── Component Scores ──────────────────────────────
            with comp_ph.container():
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("👁 Eye",       f"{eye_score}")
                c2.metric("🧍 Posture",   f"{posture_score}")
                c3.metric("Screen",       f"{de.screen_time_score}")
                c4.metric("Alertness",    f"{drowsiness_score}")

            # ── Trend ─────────────────────────────────────────
            with trend_ph.container():
                trend          = pt.get_trend()
                d_level, d_msg = dd.get_alert_level()
                st.markdown(f"**Posture Trend:** {trend}")
                st.markdown(f"**Drowsiness:** {d_msg}")
                st.markdown(
                    f"**Session:** "
                    f"{de.get_session_duration_minutes()} min")

            # ── Chart every 20 frames ─────────────────────────
            if frame_count % 20 == 0:
                times, scores = de.get_history_for_chart()
                if scores:
                    df = pd.DataFrame({
                        "Minutes Ago": times,
                        "DES Score":   scores,
                    })
                    chart_ph.line_chart(df.set_index("Minutes Ago"))

            # ── Smart Predictor ───────────────────────────────
            should_alert, pred_msg = sbp.get_recommendation()
            with predict_ph.container():
                if should_alert:
                    st.warning(f"Smart Predictor: {pred_msg}")
                else:
                    st.info(f"Smart Predictor: {pred_msg}")

            time.sleep(0.1)   # 10 FPS - smooth!

        # Cleanup
        face_landmarker.close()
        pose_landmarker.close()
        cap.release()

else:
    cam_ph.info(
        "Click Start Monitoring in the sidebar to begin. "
        "Make sure webcam is connected."
    )
    with des_ph.container():
        st.metric("DES Score", "-- / 100")
        st.progress(0)
        st.info("System ready. Waiting to start...")

# ── Footer ────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center; padding: 12px 0;'>"
    "<span style='color: #94a3b8; "
    "font-size: 13px; letter-spacing: 1px; font-weight: 500;'>"
    "Built with Python · MediaPipe · TensorFlow · Streamlit &nbsp;|&nbsp; "
    "NHCE Department of AI and ML &nbsp;|&nbsp; 24AIM48"
    "</span></div>",
    unsafe_allow_html=True,
)
