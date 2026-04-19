import streamlit as st
import pandas as pd
import joblib

# =========================
# LOAD MODEL
# =========================
model_clf = joblib.load("model_classification.pkl")
model_reg = joblib.load("model_regression.pkl")

st.set_page_config(page_title="Student Placement Predictor", layout="wide")

# =========================
# TITLE
# =========================
st.title("🎓 Student Placement & Salary Prediction")
st.markdown("Masukkan data mahasiswa untuk memprediksi placement dan salary")

# =========================
# SIDEBAR INPUT
# =========================
st.sidebar.header("Input Data")

def user_input():
    gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
    branch = st.sidebar.selectbox("Branch", ["CSE", "ECE", "ME", "CE"])
    
    cgpa = st.sidebar.slider("CGPA", 0.0, 10.0, 7.0)
    tenth = st.sidebar.slider("10th Percentage", 0.0, 100.0, 70.0)
    twelfth = st.sidebar.slider("12th Percentage", 0.0, 100.0, 70.0)

    study_hours = st.sidebar.slider("Study Hours/Day", 0.0, 12.0, 4.0)
    attendance = st.sidebar.slider("Attendance %", 0.0, 100.0, 75.0)

    coding = st.sidebar.slider("Coding Skill", 1, 10, 5)
    communication = st.sidebar.slider("Communication Skill", 1, 10, 5)
    aptitude = st.sidebar.slider("Aptitude Skill", 1, 10, 5)

    internships = st.sidebar.slider("Internships", 0, 5, 1)
    projects = st.sidebar.slider("Projects", 0, 10, 2)

    backlogs = st.sidebar.slider("Backlogs", 0, 10, 0)

    part_time = st.sidebar.selectbox("Part Time Job", ["Yes", "No"])
    internet = st.sidebar.selectbox("Internet Access", ["Yes", "No"])

    extracurricular = st.sidebar.selectbox("Extracurricular", ["Yes", "No"])
    
    sleep_hours = st.sidebar.slider("Sleep Hours", 0.0, 12.0, 6.0)
    stress_level = st.sidebar.slider("Stress Level", 1, 10, 5)
    
    hackathons = st.sidebar.slider("Hackathons Participated", 0, 10, 1)
    certifications = st.sidebar.slider("Certifications", 0, 10, 1)
    
    family_income = st.sidebar.selectbox("Family Income", ["Low", "Medium", "High"])
    city_tier = st.sidebar.selectbox("City Tier", ["Tier 1", "Tier 2", "Tier 3"])

    data = {
        "gender": gender,
        "branch": branch,
        "cgpa": cgpa,
        "tenth_percentage": tenth,
        "twelfth_percentage": twelfth,
        "study_hours_per_day": study_hours,
        "attendance_percentage": attendance,
        "coding_skill_rating": coding,
        "communication_skill_rating": communication,
        "aptitude_skill_rating": aptitude,
        "internships_completed": internships,
        "projects_completed": projects,
        "backlogs": backlogs,
        "part_time_job": part_time,
        "internet_access": internet,
        "sleep_hours": sleep_hours,
        "stress_level": stress_level,
        "hackathons_participated": hackathons,
        "certifications_count": certifications,
        "family_income_level": family_income,
        "city_tier": city_tier,
        "extracurricular_involvement": extracurricular
    }

    return pd.DataFrame([data])


input_df = user_input()

# =========================
# SHOW INPUT
# =========================
st.subheader("📊 Input Data")
st.write(input_df)

# =========================
# PREDICTION
# =========================
if st.button("🚀 Predict"):
    
    pred_class = model_clf.predict(input_df)[0]
    pred_salary = model_reg.predict(input_df)[0]

    # probability
    probs = model_clf.predict_proba(input_df)[0]
    classes = model_clf.classes_

    # mapping class dengan probability
    prob_dict = dict(zip(classes, probs))

    # urutan class asli dari model
    class_0 = classes[0]
    class_1 = classes[1]

    not_placed_prob = prob_dict[class_0] * 100
    placed_prob = prob_dict[class_1] * 100
    st.subheader("🎯 Prediction Result")

    # Classification
    st.markdown("### 📌 Placement Status")

    if placed_prob >= 50:
        st.success("✅ Likely Placed")
    else:
        st.error("❌ Not Placed")

    # Probability
    st.markdown("### 📊 Placement Probability")
    st.progress(int(placed_prob))
    st.write(f"Placed: **{placed_prob:.2f}%**")
    st.write(f"Not Placed: **{not_placed_prob:.2f}%**")

    # Regression
    st.markdown("### 💰 Salary Prediction")
    st.info(f"Estimated Salary: {max(0, pred_salary):.2f} LPA")
