import streamlit as st
import pandas as pd
import joblib

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="🫀",
    layout="wide"
)

# =====================================================
# LOAD MODEL
# =====================================================

model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# =====================================================
# DESIGN TOKENS
# =====================================================
# Ink indigo (dark surfaces) ............. #0B1030
# App background (soft violet/cyan wash) . #F5F6FC
# Cyan (vitals accent) ................... #06B6D4
# Violet (cardiac accent) ................ #7C3AED
# Signal gradient (primary) .............. cyan -> violet
# Coral (high risk) ...................... #E11D48
# Mint (low risk) ......................... #059669
# Amber (caution / neutral) .............. #D97706

INK = "#0B1030"
CYAN = "#06B6D4"
VIOLET = "#7C3AED"
TEAL = "#0D9488"          # kept for backward compatibility in a few spots
CORAL = "#E11D48"
MINT = "#059669"
AMBER = "#D97706"
GRAD = "linear-gradient(90deg, #06B6D4, #7C3AED)"

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap" rel="stylesheet">

<style>

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

html, body, [class*="css"]{
    font-family:'Inter', sans-serif;
}

.stApp{
    background:
        radial-gradient(circle at 4% -6%, rgba(6,182,212,0.10), transparent 42%),
        radial-gradient(circle at 100% 0%, rgba(124,58,237,0.08), transparent 40%),
        #F5F6FC;
}

.block-container{
    padding-top:2rem;
    padding-left:3rem;
    padding-right:3rem;
    max-width:1360px;
}

/* ---------- Sidebar ---------- */

[data-testid="stSidebar"]{
    background:
        linear-gradient(195deg, #0B1030 0%, #1B1548 55%, #191033 100%);
    border-right:1px solid rgba(255,255,255,0.06);
}

[data-testid="stSidebar"] *{
    color:#E8EEF7 !important;
}

.sb-brand{
    font-family:'Space Grotesk', sans-serif;
    font-size:22px;
    font-weight:700;
    letter-spacing:0.2px;
    margin-bottom:0px;
}

.sb-sub{
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    letter-spacing:2px;
    text-transform:uppercase;
    color:#5EEAD4 !important;
    margin-top:2px;
}

.sb-rule{
    height:1px;
    background:rgba(255,255,255,0.12);
    border:none;
    margin:18px 0;
}

.sb-block{
    background:rgba(255,255,255,0.05);
    border:1px solid rgba(255,255,255,0.09);
    border-radius:12px;
    padding:14px 16px;
    font-size:13.5px;
    line-height:1.55;
    margin-bottom:14px;
}

.sb-feature{
    display:flex;
    align-items:center;
    gap:10px;
    font-size:13.5px;
    padding:6px 0;
}

.sb-dot{
    width:6px;
    height:6px;
    border-radius:50%;
    background:#22D3EE;
    box-shadow:0 0 8px rgba(34,211,238,0.7);
    flex-shrink:0;
}

.sb-warn{
    border-left:3px solid #F59E0B;
    background:rgba(245,158,11,0.14);
    border-radius:8px;
    padding:12px 14px;
    font-size:12.5px;
    line-height:1.5;
}

/* ---------- Header ---------- */

.eyebrow{
    font-family:'JetBrains Mono', monospace;
    font-size:12.5px;
    letter-spacing:3px;
    text-transform:uppercase;
    font-weight:700;
    margin-bottom:10px;
    background:linear-gradient(90deg, #06B6D4, #7C3AED);
    -webkit-background-clip:text;
    background-clip:text;
    -webkit-text-fill-color:transparent;
    display:inline-block;
}

.main-title{
    font-family:'Space Grotesk', sans-serif;
    font-size:44px;
    font-weight:700;
    color:#0B1030;
    line-height:1.1;
    margin-bottom:10px;
    letter-spacing:-0.5px;
}

.subtitle{
    font-size:16.5px;
    color:#54627A;
    max-width:640px;
    line-height:1.6;
    margin-bottom:6px;
}

/* ---------- Step strip ---------- */

.step-strip{
    display:flex;
    gap:0;
    margin:30px 0 26px 0;
    border-radius:14px;
    overflow:hidden;
    border:1px solid #DCE7F4;
}

.step{
    flex:1;
    background:#FFFFFF;
    padding:14px 20px;
    position:relative;
    display:flex;
    align-items:center;
    gap:12px;
}

.step + .step{
    border-left:1px solid #E6EDF5;
}

.step-num{
    font-family:'JetBrains Mono', monospace;
    font-size:13px;
    font-weight:700;
    width:26px;
    height:26px;
    border-radius:50%;
    display:flex;
    align-items:center;
    justify-content:center;
    flex-shrink:0;
    color:#FFFFFF;
}

.step:nth-child(1) .step-num{ background:#06B6D4; box-shadow:0 4px 10px rgba(6,182,212,0.35); }
.step:nth-child(2) .step-num{ background:#7C3AED; box-shadow:0 4px 10px rgba(124,58,237,0.35); }
.step:nth-child(3) .step-num{ background:linear-gradient(135deg,#06B6D4,#7C3AED); box-shadow:0 4px 10px rgba(124,58,237,0.3); }

.step-label{
    font-size:13.5px;
    font-weight:600;
    color:#1F2A3D;
}

.step-sub{
    font-size:11.5px;
    color:#8B96A8;
}

/* ---------- Cards (Streamlit container(key=...) wrappers) ---------- */

div[class*="st-key-vitals_panel"],
div[class*="st-key-guidance_panel"],
div[class*="st-key-summary_panel"]{
    background:#FFFFFF;
    border:1px solid #E7E9F5;
    border-radius:18px;
    padding:30px 32px 10px 32px;
    box-shadow:0 16px 34px rgba(11,16,48,0.07);
    margin-bottom:22px;
    position:relative;
}

div[class*="st-key-vitals_panel"]::before,
div[class*="st-key-guidance_panel"]::before,
div[class*="st-key-summary_panel"]::before{
    content:"";
    position:absolute;
    top:0; left:0; right:0;
    height:4px;
    border-radius:18px 18px 0 0;
    background:linear-gradient(90deg, #06B6D4, #7C3AED);
}

.panel-head{
    display:flex;
    align-items:center;
    gap:12px;
    margin-bottom:6px;
}

.panel-icon{
    width:38px;
    height:38px;
    border-radius:10px;
    background:linear-gradient(135deg, rgba(6,182,212,0.14), rgba(124,58,237,0.14));
    display:flex;
    align-items:center;
    justify-content:center;
    font-size:19px;
    flex-shrink:0;
}

.panel-title{
    font-family:'Space Grotesk', sans-serif;
    font-size:22px;
    font-weight:700;
    color:#0B1030;
}

.panel-desc{
    font-size:13.5px;
    color:#8B96A8;
    margin-bottom:22px;
    margin-left:50px;
}

.group-label{
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    letter-spacing:1.5px;
    text-transform:uppercase;
    font-weight:700;
    margin:4px 0 14px 0;
    border-bottom:1px dashed #D8E4F0;
    padding-bottom:8px;
}

.group-label.cyan{ color:#0891B2; }
.group-label.violet{ color:#7C3AED; }

/* ---------- Inputs ---------- */

label, .stSelectbox label, .stNumberInput label, .stSlider label{
    color:#33405A !important;
    font-weight:600 !important;
    font-size:13.5px !important;
}

.stSelectbox div[data-baseweb="select"] > div{
    background:#F8F9FE !important;
    border:1px solid #DCE0F2 !important;
    border-radius:10px !important;
    color:#111827 !important;
}

.stNumberInput input{
    background:#F8F9FE !important;
    color:#111827 !important;
    border-radius:10px !important;
    border:1px solid #DCE0F2 !important;
}

.stSlider [data-baseweb="slider"]{
    padding-top:6px;
}

div[data-testid="stTickBar"]{
    display:none;
}

/* Slider track/thumb in cyan instead of default red */
.stSlider div[data-baseweb="slider"] > div:nth-child(2){
    background:linear-gradient(90deg, #06B6D4, #7C3AED) !important;
}

.stSlider div[role="slider"]{
    background-color:#06B6D4 !important;
    border-color:#06B6D4 !important;
    box-shadow:0 0 0 6px rgba(6,182,212,0.15) !important;
}

/* ---------- Button ---------- */

.stButton>button{
    width:100%;
    height:58px;
    background:linear-gradient(90deg,#06B6D4,#7C3AED);
    color:white;
    font-size:16.5px;
    font-weight:700;
    letter-spacing:0.3px;
    border:none;
    border-radius:14px;
    box-shadow:0 12px 26px rgba(124,58,237,.28);
    transition:transform .15s ease, box-shadow .15s ease;
}

.stButton>button:hover{
    background:linear-gradient(90deg,#0891B2,#6D28D9);
    transform:translateY(-1px);
    box-shadow:0 14px 30px rgba(124,58,237,.35);
}

/* ---------- Result banner ---------- */

.result-banner{
    border-radius:18px;
    padding:26px 32px;
    display:flex;
    align-items:center;
    gap:20px;
    margin-bottom:6px;
    position:relative;
    overflow:hidden;
}

.result-icon{
    width:56px;
    height:56px;
    border-radius:16px;
    display:flex;
    align-items:center;
    justify-content:center;
    font-size:28px;
    flex-shrink:0;
}

.result-high{
    background:linear-gradient(120deg, rgba(225,29,72,0.14), rgba(251,113,133,0.04));
    border:1px solid rgba(225,29,72,0.28);
}

.result-high .result-icon{
    background:linear-gradient(135deg, #FB7185, #E11D48);
    box-shadow:0 8px 18px rgba(225,29,72,0.3);
}

.result-low{
    background:linear-gradient(120deg, rgba(5,150,105,0.14), rgba(52,211,153,0.04));
    border:1px solid rgba(5,150,105,0.28);
}

.result-low .result-icon{
    background:linear-gradient(135deg, #34D399, #059669);
    box-shadow:0 8px 18px rgba(5,150,105,0.3);
}

.result-badge{
    font-family:'Space Grotesk', sans-serif;
    font-size:26px;
    font-weight:700;
}

.result-note{
    font-size:14px;
    color:#54627A;
    margin-top:4px;
    line-height:1.5;
}

/* ---------- Recommendation chips ---------- */

.rec-card{
    background:#FAFBFF;
    border:1px solid #E7E9F5;
    border-left:4px solid var(--rc-color, #06B6D4);
    border-radius:14px;
    padding:20px 22px;
}

.rec-card-title{
    font-family:'JetBrains Mono', monospace;
    font-size:11px;
    letter-spacing:1.5px;
    text-transform:uppercase;
    font-weight:700;
    margin-bottom:12px;
}

.rec-item{
    font-size:14px;
    color:#33405A;
    padding:7px 0;
    border-bottom:1px dashed #E6EDF5;
}

.rec-item:last-child{
    border-bottom:none;
}

/* ---------- Divider ---------- */

.section-divider{
    height:1px;
    background:#E2E9F2;
    border:none;
    margin:36px 0 26px 0;
}

.foot-note{
    font-size:12px;
    color:#9AA6B8;
    text-align:center;
    margin-top:8px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("""
    <div class="sb-brand">🫀 Heart Disease</div>
    <div class="sb-sub">Prediction System</div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="sb-rule">', unsafe_allow_html=True)

    st.markdown("""
    <div class="sb-block">
    Estimates the likelihood of heart disease from a patient's
    clinical profile using a trained K-Nearest Neighbors model.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sb-feature"><div class="sb-dot"></div> Instant on-device inference</div>
    <div class="sb-feature"><div class="sb-dot"></div> KNN classification model</div>
    <div class="sb-feature"><div class="sb-dot"></div> Exportable CSV report</div>
    <div class="sb-feature"><div class="sb-dot"></div> 11-parameter clinical intake</div>
    """, unsafe_allow_html=True)

    st.markdown('<hr class="sb-rule">', unsafe_allow_html=True)

    st.markdown("""
    <div class="sb-warn">⚠ For educational use only — not a substitute for professional medical diagnosis.</div>
    """, unsafe_allow_html=True)

# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div class="eyebrow">Clinical Decision Support · Demo</div>
<div class="main-title">Heart Disease Prediction System</div>
<div class="subtitle">
Enter a patient's vitals and cardiac signals below. The model reads across
all eleven parameters to produce a risk read-out in seconds.
</div>
""", unsafe_allow_html=True)

# Step strip — encodes the actual intake sequence: vitals, then cardiac signals, then the result
st.markdown("""
<div class="step-strip">
    <div class="step">
        <div class="step-num">01</div>
        <div><div class="step-label">Patient Vitals</div><div class="step-sub">Age, BP, cholesterol</div></div>
    </div>
    <div class="step">
        <div class="step-num">02</div>
        <div><div class="step-label">Cardiac Signals</div><div class="step-sub">ECG, angina, ST slope</div></div>
    </div>
    <div class="step">
        <div class="step-num">03</div>
        <div><div class="step-label">Risk Read-out</div><div class="step-sub">Prediction & guidance</div></div>
    </div>
</div>
""", unsafe_allow_html=True)

# =====================================================
# INPUT PANEL
# =====================================================

with st.container(key="vitals_panel"):

    st.markdown("""
    <div class="panel-head">
        <div class="panel-icon">🩺</div>
        <div class="panel-title">Patient Information</div>
    </div>
    <div class="panel-desc">Fill in every field for the most reliable read-out.</div>
    """, unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")

    # ---------------- LEFT ----------------

    with left:

        st.markdown('<div class="group-label cyan">Vitals</div>', unsafe_allow_html=True)

        age = st.slider("Age", 18, 100, 40)
        sex = st.selectbox("Gender", ["M", "F"])
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, 120)
        cholesterol = st.number_input("Cholesterol (mg/dL)", 0, 700, 200)
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1], format_func=lambda x: "Yes" if x else "No")

    # ---------------- RIGHT ----------------

    with right:

        st.markdown('<div class="group-label violet">Cardiac Signals</div>', unsafe_allow_html=True)

        chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        max_hr = st.slider("Maximum Heart Rate", 60, 220, 150)
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"], format_func=lambda x: "Yes" if x == "Y" else "No")
        oldpeak = st.slider("Oldpeak (ST depression)", 0.0, 6.5, 1.0, step=0.1)
        st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    st.markdown("<br>", unsafe_allow_html=True)

    predict = st.button("🫀  Run Risk Prediction", use_container_width=True)


# =====================================================
# PREDICTION
# =====================================================

if predict:

    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    st.markdown("""
    <div class="eyebrow">Step 03</div>
    """, unsafe_allow_html=True)

    if prediction == 1:
        st.markdown(f"""
        <div class="result-banner result-high">
            <div class="result-icon">❤️‍🩹</div>
            <div>
                <div class="result-badge" style="color:{CORAL};">High Risk of Heart Disease</div>
                <div class="result-note">
                The model flags an elevated likelihood of heart disease based on the
                values provided. Please consult a qualified healthcare professional
                for further evaluation and testing.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-banner result-low">
            <div class="result-icon">💚</div>
            <div>
                <div class="result-badge" style="color:{MINT};">Low Risk of Heart Disease</div>
                <div class="result-note">
                The model indicates a lower likelihood of heart disease based on the
                values provided. Keep up routine check-ins with your care provider.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ---------------- Recommendations ----------------

    with st.container(key="guidance_panel"):

        st.markdown("""
        <div class="panel-head">
            <div class="panel-icon">📋</div>
            <div class="panel-title">Guidance</div>
        </div>
        """, unsafe_allow_html=True)

        rec_col1, rec_col2 = st.columns(2, gap="large")

        if prediction == 1:
            with rec_col1:
                st.markdown(f"""
                <div class="rec-card" style="--rc-color:{CORAL};">
                    <div class="rec-card-title" style="color:{CORAL};">Immediate Steps</div>
                    <div class="rec-item">🩺 Consult a cardiologist</div>
                    <div class="rec-item">🩸 Monitor blood pressure regularly</div>
                    <div class="rec-item">💊 Take prescribed medication as directed</div>
                    <div class="rec-item">🥗 Follow a heart-healthy diet</div>
                </div>
                """, unsafe_allow_html=True)
            with rec_col2:
                st.markdown(f"""
                <div class="rec-card" style="--rc-color:{AMBER};">
                    <div class="rec-card-title" style="color:{AMBER};">Lifestyle Adjustments</div>
                    <div class="rec-item">🚭 Avoid smoking and secondhand smoke</div>
                    <div class="rec-item">🏃 Exercise regularly, within medical advice</div>
                    <div class="rec-item">😴 Sleep 7–8 hours a night</div>
                    <div class="rec-item">🧘 Reduce and manage stress</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            with rec_col1:
                st.markdown(f"""
                <div class="rec-card" style="--rc-color:{MINT};">
                    <div class="rec-card-title" style="color:{MINT};">Keep Doing</div>
                    <div class="rec-item">🥗 Maintain a balanced, healthy diet</div>
                    <div class="rec-item">🏃 Continue regular exercise</div>
                    <div class="rec-item">💧 Stay hydrated</div>
                    <div class="rec-item">😴 Get enough sleep</div>
                </div>
                """, unsafe_allow_html=True)
            with rec_col2:
                st.markdown(f"""
                <div class="rec-card" style="--rc-color:{VIOLET};">
                    <div class="rec-card-title" style="color:{VIOLET};">Stay Ahead</div>
                    <div class="rec-item">❤️ Schedule an annual heart check-up</div>
                    <div class="rec-item">⚖️ Maintain a healthy weight</div>
                    <div class="rec-item">🚭 Avoid smoking</div>
                    <div class="rec-item">😊 Stay active day to day</div>
                </div>
                """, unsafe_allow_html=True)

    # ---------------- Summary table ----------------

    with st.container(key="summary_panel"):

        st.markdown("""
        <div class="panel-head">
            <div class="panel-icon">🗂️</div>
            <div class="panel-title">Prediction Summary</div>
        </div>
        """, unsafe_allow_html=True)

        summary = pd.DataFrame({
            "Parameter": [
                "Age", "Gender", "Chest Pain", "Resting BP", "Cholesterol",
                "Fasting Blood Sugar", "Resting ECG", "Maximum Heart Rate",
                "Exercise Angina", "Oldpeak", "ST Slope", "Prediction"
            ],
            "Value": [
                age,
                "Male" if sex == "M" else "Female",
                chest_pain,
                resting_bp,
                cholesterol,
                "Yes" if fasting_bs else "No",
                resting_ecg,
                max_hr,
                "Yes" if exercise_angina == "Y" else "No",
                oldpeak,
                st_slope,
                "High Risk" if prediction == 1 else "Low Risk"
            ]
        })

        st.dataframe(summary, use_container_width=True, hide_index=True)

        csv = summary.to_csv(index=False).encode()

        st.download_button(
            "📥  Download Prediction Report",
            csv,
            "Heart_Disease_Report.csv",
            "text/csv",
            use_container_width=True
        )

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

st.markdown("""
<div class="foot-note">⚠ This application is intended for educational purposes only and should not be considered a medical diagnosis.</div>
""", unsafe_allow_html=True)