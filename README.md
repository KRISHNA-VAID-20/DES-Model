# 🖥️ DES Score System
## Personalized Digital Eye-Strain & Posture Score System
### NHCE | Department of AI & ML | 24AIM48 Mini Project

---

## 📁 Project Files
```
DES_Complete/
├── app.py                    ← Main Streamlit dashboard
├── eye_tracker.py            ← EAR + blink + gaze detection
├── posture_tracker.py        ← Transformer posture classifier
├── drowsiness_detector.py    ← Drowsiness detection
├── smart_break_predictor.py  ← Proactive break alerts
├── des_score.py              ← DES Score engine
├── requirements.txt          ← All libraries
├── README.md                 ← This file
└── .streamlit/
    └── config.toml           ← Web settings
```

---

## ⚙️ STEP 1 — Set Up Environment

Open Anaconda Prompt:
```
conda activate des_env
```
If environment doesn't exist yet:
```
conda create -n des_env python=3.11
conda activate des_env
```

---

## 📦 STEP 2 — Install Libraries
```
pip install opencv-python mediapipe numpy tensorflow streamlit pandas scikit-learn
```

---

## ▶️ STEP 3 — Run Locally
```
cd Desktop\DES_Complete
streamlit run app.py
```
Opens at: http://localhost:8501

---

## 🌐 STEP 4 — PUBLISH TO WEB (Streamlit Cloud)

### 4a. Create GitHub Account
1. Go to https://github.com
2. Click Sign Up
3. Create free account

### 4b. Create New Repository
1. Click + (top right) → New Repository
2. Name it: des-score-system
3. Set to Public
4. Click Create Repository

### 4c. Upload Your Files
1. Click "uploading an existing file"
2. Drag and drop ALL files:
   - app.py
   - eye_tracker.py
   - posture_tracker.py
   - drowsiness_detector.py
   - smart_break_predictor.py
   - des_score.py
   - requirements.txt
3. Also create .streamlit/config.toml
4. Click Commit Changes

### 4d. Deploy on Streamlit Cloud
1. Go to https://share.streamlit.io
2. Click Sign In with GitHub
3. Click New App
4. Select your repository: des-score-system
5. Branch: main
6. Main file: app.py
7. Click Deploy!

### 4e. Get Your URL
After 2-3 minutes your app will be live at:
https://YOUR-NAME-des-score-system.streamlit.app

Share this URL with anyone!

---

## 🎯 How to Use the App
1. Open URL in browser
2. Click Allow when browser asks for camera
3. Click Start Monitoring in sidebar
4. Sit upright and blink normally for 2 minutes (calibration)
5. Watch your live DES Score!
6. Click I Took a Break to reset screen time

---

## 📊 DES Score Formula
```
DES = 0.30 × Eye Score
    + 0.30 × Posture Score
    + 0.20 × Screen Time Score
    + 0.20 × Drowsiness Score
```

| Score | Status | Action |
|-------|--------|--------|
| 80-100 | 🟢 Healthy | Keep going |
| 60-79 | 🟡 Moderate | Stay aware |
| 40-59 | 🟠 Warning | Fix posture, blink more |
| 0-39 | 🔴 Critical | Take a break NOW |
