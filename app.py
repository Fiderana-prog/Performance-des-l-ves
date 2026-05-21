# ============================================================
#  APPLICATION STREAMLIT — Prédiction Performance des Élèves
#  VERSION UI MODERNE & RESPONSIVE
# ============================================================

import streamlit as st
import pickle
import numpy as np
import pandas as pd

# ───────────────── CONFIG PAGE ─────────────────
st.set_page_config(
    page_title="AI Student Performance",
    page_icon="🎓",
    layout="wide"
)

# ───────────────── CSS MODERNE ─────────────────
st.markdown("""
<style>

.stApp{
    background:#f5f5f7;
    color:#111827;
}

.main-title{
    text-align:center;
    font-size:55px;
    font-weight:700;
    color:#111827;
}

.subtitle{
    text-align:center;
    color:#6b7280;
}

.score-card{
    background:white;
    border-radius:30px;
    padding:40px;
    text-align:center;
    box-shadow:0 10px 30px rgba(0,0,0,0.08);
}

.score-number{
    font-size:90px;
    font-weight:700;
    color:#2563eb;
}

.metric-card{
    background:white;
    border-radius:22px;
    padding:25px;
    box-shadow:0 4px 15px rgba(0,0,0,0.06);
    transition:0.3s;
}

.metric-card:hover{
    transform:translateY(-5px);
}

.reco-box{
    background:white;
    border-left:5px solid #2563eb;
    border-radius:14px;
    padding:15px;
    margin-bottom:10px;
}

</style>
""", unsafe_allow_html=True)

# ───────────────── LOAD MODEL ─────────────────
@st.cache_resource
def load_model():
    with open("model_prediction.pkl", "rb") as f:
        return pickle.load(f)

loaded = load_model()

if isinstance(loaded, dict):
    model = loaded["model"]
    feat_cols = loaded.get("feature_cols", None)
else:
    model = loaded
    feat_cols = None

if feat_cols is None:
    feat_cols = [
        "Hours_Studied", "Attendance", "Parental_Involvement",
        "Access_to_Resources", "Extracurricular_Activities", "Sleep_Hours",
        "Previous_Scores", "Motivation_Level", "Internet_Access",
        "Tutoring_Sessions", "Family_Income", "Teacher_Quality",
        "School_Type", "Peer_Influence", "Physical_Activity",
        "Learning_Disabilities", "Parental_Education_Level",
        "Distance_from_Home", "Gender",
    ]

# ───────────────── SIDEBAR ─────────────────
st.sidebar.title("🎓 Student Profile")

hours_studied = st.sidebar.slider("📚 Study Hours", 0, 44, 20)
attendance = st.sidebar.slider("🏫 Attendance (%)", 60, 100, 85)
previous_scores = st.sidebar.slider("📝 Previous Scores", 40, 100, 75)
tutoring = st.sidebar.slider("👨‍🏫 Tutoring Sessions", 0, 8, 2)
sleep_hours = st.sidebar.slider("😴 Sleep Hours", 4, 10, 7)
physical_act = st.sidebar.slider("🏃 Physical Activity", 0, 6, 3)

parental_inv = st.sidebar.selectbox("👨‍👩‍👧 Parental Involvement", ["Low", "Medium", "High"])
access_resources = st.sidebar.selectbox("📖 Resources Access", ["Low", "Medium", "High"])
family_income = st.sidebar.selectbox("💰 Family Income", ["Low", "Medium", "High"])
motivation = st.sidebar.selectbox("🔥 Motivation", ["Low", "Medium", "High"])
teacher_quality = st.sidebar.selectbox("👨‍🏫 Teacher Quality", ["Low", "Medium", "High"])
peer_influence = st.sidebar.selectbox("👥 Peer Influence", ["Negative", "Neutral", "Positive"])
parental_edu = st.sidebar.selectbox("🎓 Parents Education", ["High School", "College", "Postgraduate"])
distance = st.sidebar.selectbox("📍 Distance", ["Near", "Moderate", "Far"])
school_type = st.sidebar.selectbox("🏫 School Type", ["Public", "Private"])
internet = st.sidebar.selectbox("🌐 Internet", ["Yes", "No"])
extracurricular = st.sidebar.selectbox("⚽ Activities", ["Yes", "No"])
learning_dis = st.sidebar.selectbox("🧠 Learning Disabilities", ["No", "Yes"])
gender = st.sidebar.selectbox("👤 Gender", ["Male", "Female"])

# ───────────────── ENCODAGE ─────────────────
raw = {
    "Hours_Studied": hours_studied,
    "Attendance": attendance,
    "Parental_Involvement": {"High": 0, "Low": 1, "Medium": 2}[parental_inv],
    "Access_to_Resources": {"High": 0, "Low": 1, "Medium": 2}[access_resources],
    "Extracurricular_Activities": {"No": 0, "Yes": 1}[extracurricular],
    "Sleep_Hours": sleep_hours,
    "Previous_Scores": previous_scores,
    "Motivation_Level": {"High": 0, "Low": 1, "Medium": 2}[motivation],
    "Internet_Access": {"No": 0, "Yes": 1}[internet],
    "Tutoring_Sessions": tutoring,
    "Family_Income": {"High": 0, "Low": 1, "Medium": 2}[family_income],
    "Teacher_Quality": {"High": 0, "Low": 1, "Medium": 2}[teacher_quality],
    "School_Type": {"Private": 0, "Public": 1}[school_type],
    "Peer_Influence": {"Negative": 0, "Neutral": 1, "Positive": 2}[peer_influence],
    "Physical_Activity": physical_act,
    "Learning_Disabilities": {"No": 0, "Yes": 1}[learning_dis],
    "Parental_Education_Level": {"College": 0, "High School": 1, "Postgraduate": 2}[parental_edu],
    "Distance_from_Home": {"Far": 0, "Moderate": 1, "Near": 2}[distance],
    "Gender": {"Female": 0, "Male": 1}[gender],
}

input_df = pd.DataFrame([raw])[feat_cols]

# ───────────────── PREDICTION ─────────────────
score = float(np.clip(model.predict(input_df)[0], 0, 100))

# ───────────────── UI ─────────────────
st.markdown('<div class="main-title">🎓 AI Student Performance Predictor</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="subtitle">Analyse intelligente des performances académiques des élèves</div>',
    unsafe_allow_html=True
)

# SCORE STATUS
if score >= 75:
    score_class = "good"
    mention = "Excellent 🏆"
    color = "#22c55e"

elif score >= 60:
    score_class = "mid"
    mention = "Bon 👍"
    color = "#facc15"

else:
    score_class = "low"
    mention = "À améliorer 📈"
    color = "#ef4444"

# SCORE CARD
st.markdown(f"""
<div class="score-card">
    <div class="score-number {score_class}">
        {score:.1f}/100
    </div>
    <div class="score-text">
        {mention}
    </div>
</div>
""", unsafe_allow_html=True)

# PROGRESS BAR
st.markdown("### 📈 Performance Score")

st.markdown(f"""
<div class="progress-container">
    <div class="progress-bar"
         style="width:{score}%; background:{color};">
         {score:.1f}%
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# METRICS
st.markdown("## 📊 Key Indicators")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">📚 Study Hours</div>
        <div class="metric-value">{hours_studied}h</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">🏫 Attendance</div>
        <div class="metric-value">{attendance}%</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">📝 Previous Scores</div>
        <div class="metric-value">{previous_scores}</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">👨‍🏫 Tutoring</div>
        <div class="metric-value">{tutoring}</div>
    </div>
    """, unsafe_allow_html=True)

# RECOMMANDATIONS
st.markdown("## 💡 Recommendations")

conseils = []

if hours_studied < 20:
    conseils.append("📚 Increase study hours to at least 20h/week.")

if attendance < 80:
    conseils.append("🏫 Improve attendance for better academic consistency.")

if tutoring < 2:
    conseils.append("👨‍🏫 Add more tutoring sessions.")

if sleep_hours < 7:
    conseils.append("😴 Sleep 7-8 hours for better concentration.")

if motivation == "Low":
    conseils.append("🔥 Set clear learning goals to improve motivation.")

if peer_influence == "Negative":
    conseils.append("👥 Avoid negative peer influence.")

if not conseils:
    conseils.append("🎉 Excellent profile! Keep maintaining these habits.")

for c in conseils:
    st.markdown(f"""
    <div class="reco-box">
        {c}
    </div>
    """, unsafe_allow_html=True)

# DEBUG
with st.expander("🔍 Encoded Data Sent To Model"):
    st.dataframe(input_df, use_container_width=True)