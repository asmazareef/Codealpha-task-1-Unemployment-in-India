import streamlit as st # Streamlit for UI (used to create interactive web applications for data science and machine learning).
import pandas as pd # Used for data manipulation and analysis (tabular data).
import numpy as np # For numerical operations, especially with arrays and matrices.
import pickle # Used to save and load python objects.
import matplotlib.pyplot as plt # For data visualization (making graphs, charts and plots).
from datetime import datetime # To extract year/month from date columns.
import joblib # Used to save and load ML models
import os # Provides functions to interact with the operating system.

# PAGE CONFIGURATON
st.set_page_config(
    page_title="Unemployment Prediction Dashboard",
    page_icon="📊",
    layout="centered"
)

# CUSTOM CSS STYLING

st.markdown("""
<style>
.reportview-container {
    background: linear-gradient(to bottom right, #eef3fa, #ffffff);
}

.sidebar .sidebar-content {
    background-color: #f0f4fa;
}
            
h1, h2, h3, h4 {
    color: #1f77b4;
}
            
.stButton>button {
    background-color: #1f77b4;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 1em;
}

.stButton>button:hover {
    background-color: #125b99;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# APP HEADER
st.markdown("<h1 style='text-align:center;'>📊 Unemployment Rate Prediction Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align:center; color:gray;'>Predict and visualize unemployment trends by region and area in India</h4>", unsafe_allow_html=True)
st.write("")

# LOAD TRAINED MODEL
try:

    with open ("area_mapping.pkl", "rb") as f:
        area_mapping = pickle.load(f)

    with open("region_encoder.pkl","rb") as f:
        le= pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    model = joblib.load("Unemployment_model.h5")

    st.sidebar.success("✅ All model files loaded successfully")

except Exception as e:
    st.sidebar.error(f"❌ Model or related files not found!")
    st.stop()


# SIDEBAR FILTERS

st.sidebar.header("⚙️ Input Settings")

region = st.sidebar.selectbox(
    "Select Region", le.classes_)

area = st.sidebar.radio("Select Area", ["Rural", "Urban"])
year = st.sidebar.number_input("Enter Year", min_value=2016, max_value=2030, value=datetime.now().year)
month = st.sidebar.slider("Select Month", 1, 12, datetime.now().month)
employed = st.sidebar.number_input("Estimated Employed", min_value=0, value=12000000)
labour_participation = st.sidebar.number_input("Labour Participation Rate (%)", min_value=0.0, max_value=100.0, value=45.0)


# DATA PREPARATION
# Encode region and area
region_encoded = le.transform([region])[0]
area_encoded = area_mapping[area]

# Derived features (must match training logic)
employed_per_lpr = employed / (labour_participation + 1e-5)
region_mean_unemp = np.random.uniform(3, 10)       
month_trend = month / 12.0
unemp_change = np.random.uniform(-2, 2)            


features = [
    'Region', 'Area', 'Year', 'Month',
    'Estimated Employed', 'Estimated Labour Participation Rate (%)',
    'Employed_per_LPR', 'Region_Mean_Unemp', 'Month_Trend', 'Unemp_Change'
]
# Combine all 10 features (exact training order)
input_data = pd.DataFrame([[
    region_encoded, area_encoded, year, month,
    employed, labour_participation,
    employed_per_lpr, region_mean_unemp, month_trend, unemp_change
]], columns=features)

# PREDICTION & VISUALIZATION
st.markdown("---")
st.subheader("🔮 Model Prediction")

if st.button("Predict Unemployment Rate"):
    try:
        scaled_input = scaler.transform(input_data)
        prediction = model.predict(scaled_input)
        if isinstance(prediction,(list, np.ndarray)):
            predicted_value = round(float(prediction[0]), 2)
        else:
            predicted_value = round(float(prediction),2)


        # Metric card
        st.markdown("<h3 style='text-align:center; color:#1f77b4;'>Predicted Unemployment Rate</h3>",unsafe_allow_html=True)
        st.metric(label="", value=f"{predicted_value} %")


        # Trend Visualization 

        st.markdown("### 📈 Unemployment Trend Visualization")

        trend_df = pd.DataFrame({
            "Region": [region_encoded] * 12,
            "Area": [area_encoded] * 12,
            "Year": [year] * 12,
            "Month": list(range(1, 13)),
            "Estimated Employed": [employed] * 12,
            "Estimated Labour Participation Rate (%)": [labour_participation] * 12,
            "Employed_per_LPR": [employed / (labour_participation + 1e-5)] * 12,
            "Region_Mean_Unemp": [region_mean_unemp] * 12,
            "Month_Trend": [m / 12.0 for m in range(1, 13)],
            "Unemp_Change": [unemp_change] * 12
        })

        # Ensure same order as training
        trend_df = trend_df[features]


        scaled_trend = scaler.transform(trend_df)
        trend_df["Predicted Rate"] = model.predict(scaled_trend)

        fig, ax = plt.subplots(figsize=(7,4))
        ax.plot(trend_df["Month"], trend_df["Predicted Rate"], marker="o", linewidth=2, color="#1f77b4")
        ax.axhline(predicted_value, color='orange', linestyle='--', label="Current prediction")
        ax.set_title(f"Unemployment Trend - {region} ({area})", fontsize=13, color="#1f77b4")
        ax.set_xlabel("Month")
        ax.set_ylabel("Predicted Unemployment Rate (%)")
        ax.legend()
        st.pyplot(fig)
    except Exception as e:
        st.error(f" Error while predicting: {e}")

# INPUT SUMMARY 
st.markdown("---")
st.subheader("🧾 Input Summary")
st.dataframe(input_data)

# FOOTER

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:gray;'>Developed by <b>Asma Zareef</b> | Powered by Streamlit 🚀</p>", unsafe_allow_html=True)
