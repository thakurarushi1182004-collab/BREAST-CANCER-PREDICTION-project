import streamlit as st
import numpy as np
import pickle

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Page config
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🩺",
    layout="wide"
)

# Custom CSS for better UI
st.markdown("""
    <style>
        .main-title {
            font-size: 40px;
            font-weight: 700;
            color: #4CAF50;
            text-align: center;
            margin-bottom: 10px;
        }
        .sub-title {
            font-size: 18px;
            text-align: center;
            color: #555;
            margin-bottom: 30px;
        }
        .section-card {
            background: rgba(255, 255, 255, 0.75);
            padding: 25px;
            border-radius: 15px;
            box-shadow: 0px 4px 20px rgba(0,0,0,0.1);
        }
        .result-success {
            background: #d4edda;
            border-left: 6px solid #28a745;
            padding: 15px;
            border-radius: 10px;
            font-size: 20px;
            margin-top: 20px;
        }
        .result-error {
            background: #f8d7da;
            border-left: 6px solid #dc3545;
            padding: 15px;
            border-radius: 10px;
            font-size: 20px;
            margin-top: 20px;
        }
    </style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("⚙️ Controls")
st.sidebar.info("Enter tumor measurement values to predict whether cancer is **Benign or Malignant.**")

# Title
st.markdown("<div class='main-title'>🩺 Breast Cancer Prediction System</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>A Machine Learning-powered medical risk detection tool</div>", unsafe_allow_html=True)

# Layout - Two Columns
col1, col2 = st.columns(2)

with col1:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    radius_mean = st.number_input("🔹 Radius Mean", 0.0, 30.0, 10.0)
    texture_mean = st.number_input("🔹 Texture Mean", 0.0, 50.0, 20.0)
    perimeter_mean = st.number_input("🔹 Perimeter Mean", 0.0, 250.0, 70.0)
    area_mean = st.number_input("🔹 Area Mean", 0.0, 3000.0, 500.0)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    smoothness_mean = st.number_input("🔹 Smoothness Mean", 0.0, 1.0, 0.1)
    compactness_mean = st.number_input("🔹 Compactness Mean", 0.0, 1.0, 0.1)
    concavity_mean = st.number_input("🔹 Concavity Mean", 0.0, 1.0, 0.1)
    concave_points_mean = st.number_input("🔹 Concave Points Mean", 0.0, 1.0, 0.05)
    symmetry_mean = st.number_input("🔹 Symmetry Mean", 0.0, 1.0, 0.2)
    st.markdown("</div>", unsafe_allow_html=True)

# Prepare data
input_data = np.array([[radius_mean, texture_mean, perimeter_mean, area_mean,
                        smoothness_mean, compactness_mean, concavity_mean,
                        concave_points_mean, symmetry_mean]])

scaled_data = scaler.transform(input_data)

st.write("")
center_btn = st.columns([1,2,1])[1]  # center align button

with center_btn:
    predict_btn = st.button("🔍 Predict", use_container_width=True)

# Prediction
if predict_btn:
    prediction = model.predict(scaled_data)[0]

    if prediction == 1:
        st.markdown("<div class='result-error'>⚠️ <b>Malignant Tumor Detected</b><br>High Risk — Immediate medical diagnosis advised.</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result-success'>✅ <b>Benign Tumor</b><br>Low Risk — Non-cancerous.</div>", unsafe_allow_html=True)
