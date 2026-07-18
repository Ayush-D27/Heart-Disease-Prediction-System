import streamlit as st
import pandas as pd
import joblib

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Heart Disease Prediction System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# LOAD MODEL
# =====================================================

model = joblib.load("knn_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>

/* Hide Streamlit default menu/footer */
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

/* Main Background */

.stApp{
    background:#0E1117;
}

/* Page Padding */

.block-container{
    padding-top:2rem;
    padding-left:3rem;
    padding-right:3rem;
}

/* Sidebar */

[data-testid="stSidebar"]{
    background:#161B22;
    border-right:1px solid #30363D;
}

[data-testid="stSidebar"] h1{
    color:white;
}

[data-testid="stSidebar"] h2{
    color:white;
}

[data-testid="stSidebar"] p{
    color:#D1D5DB;
}

/* Buttons */

.stButton>button{

    width:100%;
    height:58px;

    border-radius:14px;

    background:linear-gradient(90deg,#DC2626,#EF4444);

    color:white;

    font-size:22px;

    font-weight:bold;

    border:none;

    transition:0.3s;

}

.stButton>button:hover{

    background:linear-gradient(90deg,#B91C1C,#DC2626);

    transform:scale(1.02);

}

/* Inputs */

.stSelectbox div[data-baseweb="select"]{

    border-radius:10px;

}

.stNumberInput input{

    border-radius:10px;

}

.stSlider{

    padding-top:15px;

}

/* Metric Cards */

div[data-testid="metric-container"]{

    background:#1E293B;

    border-radius:15px;

    padding:20px;

    border:1px solid #334155;

}

/* Cards */

.card{

background:#1E293B;

padding:25px;

border-radius:18px;

border:1px solid #334155;

box-shadow:0px 8px 20px rgba(0,0,0,.35);

}

/* Titles */

.main-title{

font-size:55px;

font-weight:700;

color:#EF4444;

text-align:center;

}

.subtitle{

font-size:20px;

color:#CBD5E1;

text-align:center;

margin-top:-10px;

}

/* Section */

.section{

font-size:34px;

font-weight:700;

color:white;

margin-top:25px;

margin-bottom:15px;

}

/* Divider */

hr{

border:1px solid #2D3748;

}

/* Success */

.success-card{

background:#14532D;

padding:20px;

border-radius:15px;

}

/* Warning */

.warning-card{

background:#7F1D1D;

padding:20px;

border-radius:15px;

}

</style>

""", unsafe_allow_html=True)

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("# ❤️ Heart Disease\nPrediction System")

    st.markdown("---")

    st.markdown("## 🩺 About")

    st.write(
        """
This application predicts the likelihood of
heart disease using Machine Learning.

It is intended for educational purposes
and demonstrates a trained **K-Nearest Neighbors (KNN)** model.
"""
    )

    st.markdown("---")

    st.markdown("## 🤖 Model")

    st.success(
"""
**Algorithm**

K-Nearest Neighbors (**KNN**)

**Dataset**

Heart Disease Dataset

**Framework**

Scikit-Learn
"""
)

    st.markdown("---")

    st.markdown("## 💻 Technologies")

    st.write("""
• Python

• Streamlit

• Pandas

• Scikit-Learn

• Joblib
""")

    st.markdown("---")

    st.info(
"""
⚠ This prediction is not a substitute for professional medical advice.
"""
)

# =====================================================
# HEADER
# =====================================================

st.markdown(
"""
<div class="main-title">

❤️ Heart Disease Prediction System

</div>

<div class="subtitle">

Predict the likelihood of heart disease using Machine Learning based on
clinical and physiological parameters.

</div>

""",
unsafe_allow_html=True
)

st.markdown("---")
# =====================================================
# PATIENT INFORMATION
# =====================================================

st.markdown(
"""
<div class="section">
👤 Patient Information
</div>
""",
unsafe_allow_html=True
)

left, right = st.columns(2, gap="large")

# =========================
# LEFT COLUMN
# =========================

with left:

    st.markdown("#### Personal Details")

    age = st.slider(
        "Age",
        18,
        100,
        40
    )

    sex = st.selectbox(
        "Gender",
        ["M", "F"]
    )

    chest_pain = st.selectbox(
        "Chest Pain Type",
        [
            "ATA",
            "NAP",
            "TA",
            "ASY"
        ],
        help="""
ATA = Atypical Angina

NAP = Non-Anginal Pain

TA = Typical Angina

ASY = Asymptomatic
"""
    )

    resting_bp = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        80,
        220,
        120
    )

    cholesterol = st.number_input(
        "Cholesterol (mg/dL)",
        0,
        700,
        200
    )

# =========================
# RIGHT COLUMN
# =========================

with right:

    st.markdown("#### Clinical Details")

    fasting_bs = st.selectbox(
        "Fasting Blood Sugar (>120 mg/dL)",
        [0,1],
        format_func=lambda x: "Yes" if x==1 else "No"
    )

    resting_ecg = st.selectbox(
        "Resting ECG",
        [
            "Normal",
            "ST",
            "LVH"
        ]
    )

    max_hr = st.slider(
        "Maximum Heart Rate",
        60,
        220,
        150
    )

    exercise_angina = st.selectbox(
        "Exercise-Induced Angina",
        [
            "Y",
            "N"
        ],
        format_func=lambda x:"Yes" if x=="Y" else "No"
    )

    oldpeak = st.slider(
        "Oldpeak (ST Depression)",
        0.0,
        6.5,
        1.0,
        step=0.1
    )

    st_slope = st.selectbox(
        "ST Slope",
        [
            "Up",
            "Flat",
            "Down"
        ]
    )

st.markdown("<br>", unsafe_allow_html=True)

# =====================================================
# QUICK OVERVIEW
# =====================================================

st.markdown("### 📋 Patient Summary")

c1,c2,c3,c4 = st.columns(4)

with c1:
    st.metric(
        "Age",
        age
    )

with c2:
    st.metric(
        "Gender",
        "Male" if sex=="M" else "Female"
    )

with c3:
    st.metric(
        "Blood Pressure",
        f"{resting_bp} mmHg"
    )

with c4:
    st.metric(
        "Cholesterol",
        f"{cholesterol} mg/dL"
    )

st.markdown("<br>", unsafe_allow_html=True)

predict = st.button(
    "❤️ Predict Heart Disease Risk",
    use_container_width=True
)

st.markdown("---")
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

    confidence = model.predict_proba(scaled_input)[0][prediction] * 100

    st.markdown("---")

    st.markdown(
        """
        <h2 style='text-align:center;color:white;'>
        📊 Prediction Result
        </h2>
        """,
        unsafe_allow_html=True
    )

    c1, c2 = st.columns([2, 1])

    with c1:

        if prediction == 1:

            st.markdown(
                """
                <div style="
                background:#7F1D1D;
                padding:30px;
                border-radius:18px;
                border-left:8px solid #EF4444;
                ">

                <h1 style="color:white;">
                ❤️ HIGH RISK
                </h1>

                <h4 style="color:#FECACA;">
                The patient may have a higher likelihood of Heart Disease.
                </h4>

                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div style="
                background:#14532D;
                padding:30px;
                border-radius:18px;
                border-left:8px solid #22C55E;
                ">

                <h1 style="color:white;">
                💚 LOW RISK
                </h1>

                <h4 style="color:#BBF7D0;">
                No significant risk of Heart Disease detected.
                </h4>

                </div>
                """,
                unsafe_allow_html=True
            )

    with c2:

        st.metric(
            "Model",
            "KNN"
        )

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    st.markdown("### 📈 Prediction Confidence")

    st.progress(confidence/100)

    if confidence >= 90:
        st.success("Excellent confidence in prediction.")
    elif confidence >= 75:
        st.info("Good confidence in prediction.")
    else:
        st.warning("Prediction confidence is moderate.")

    st.markdown("---")

    st.markdown("## ❤️ Health Recommendations")

    if prediction == 1:

        col1, col2 = st.columns(2)

        with col1:
            st.error("""
🩺 Consult a Cardiologist

💊 Follow prescribed medication

🩸 Monitor Blood Pressure

🥗 Reduce Cholesterol
""")

        with col2:
            st.warning("""
🚭 Avoid Smoking

🏃 Exercise Regularly

😴 Sleep 7–8 Hours

🧘 Reduce Stress
""")

    else:

        col1, col2 = st.columns(2)

        with col1:
            st.success("""
🥗 Maintain Healthy Diet

🏃 Continue Regular Exercise

💧 Stay Hydrated

😴 Good Sleep
""")

        with col2:
            st.success("""
❤️ Annual Heart Checkup

🚭 Avoid Smoking

⚖ Maintain Healthy Weight

😊 Keep Active
""")

    st.markdown("---")

    st.markdown("## 📋 Prediction Summary")

    summary = pd.DataFrame({
        "Parameter":[
            "Age",
            "Gender",
            "Chest Pain",
            "Resting BP",
            "Cholesterol",
            "Fasting Blood Sugar",
            "Resting ECG",
            "Maximum Heart Rate",
            "Exercise Angina",
            "Oldpeak",
            "ST Slope",
            "Model",
            "Prediction",
            "Confidence"
        ],

        "Value":[
            age,
            "Male" if sex=="M" else "Female",
            chest_pain,
            resting_bp,
            cholesterol,
            "Yes" if fasting_bs==1 else "No",
            resting_ecg,
            max_hr,
            "Yes" if exercise_angina=="Y" else "No",
            oldpeak,
            st_slope,
            "KNN",
            "High Risk" if prediction==1 else "Low Risk",
            f"{confidence:.2f}%"
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    csv = summary.to_csv(index=False).encode()

    st.download_button(
        "📥 Download Prediction Report",
        csv,
        "Heart_Disease_Report.csv",
        "text/csv",
        use_container_width=True
    )
# =====================================================
# ABOUT PROJECT
# =====================================================

st.markdown("---")

with st.expander("ℹ️ About Heart Disease Prediction System"):

    st.markdown("""
### ❤️ Heart Disease Prediction System

This application predicts the likelihood of heart disease using
Machine Learning.

The model has been trained using the **Heart Disease Dataset**
and deployed with **Streamlit** for real-time prediction.

---

### 🤖 Machine Learning Model

**Algorithm**

K-Nearest Neighbors (**KNN**)

---

### 🛠 Technology Stack

- Python
- Pandas
- NumPy
- Scikit-Learn
- Streamlit
- Joblib

---

### 📋 Workflow

1. Data Collection
2. Data Preprocessing
3. Feature Scaling
4. Model Training
5. Prediction
6. Result Visualization

---

### 🎯 Purpose

This application demonstrates how Machine Learning can assist in
early heart disease risk prediction.

It is intended **only for educational purposes.**
""")

# =====================================================
# DISCLAIMER
# =====================================================

st.warning("""
### ⚠ Medical Disclaimer

This application is intended only for educational and research purposes.

The prediction generated by this system **must not** be considered a
medical diagnosis.

Always consult a qualified healthcare professional before making
any medical decisions.
""")

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(
"""
<div style="text-align:center;padding:25px;">

<h3 style="color:#EF4444;">
❤️ Heart Disease Prediction System
</h3>

<p style="font-size:17px;color:#BBBBBB;">

Developed by <b>Ayush Deore</b>

</p>

<p style="color:#888888;">

Python • Streamlit • Scikit-Learn • KNN

</p>

<p style="color:#666666;font-size:14px;">

© 2026 Heart Disease Prediction System

</p>

</div>
""",
unsafe_allow_html=True
)
