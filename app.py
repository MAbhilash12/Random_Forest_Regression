# ==========================================
# RANDOM FOREST REGRESSOR STREAMLIT APP
# ==========================================

# ==========================================
# IMPORT LIBRARIES
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Random Forest Regressor",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# TITLE
# ==========================================

st.title("📊 Random Forest Regressor App")

st.write("Insurance Charges Prediction Using Machine Learning")

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/insurance.csv")

# ==========================================
# LOAD MODEL FILES
# ==========================================

model = joblib.load(
    "models/random_forest_model.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

label_encoders = joblib.load(
    "models/label_encoders.pkl"
)

# ==========================================
# DATASET SECTION
# ==========================================

st.header("📂 Dataset Head")

st.dataframe(df.head())

# ==========================================
# DATASET INFORMATION
# ==========================================

st.header("📊 Dataset Shape")

st.write(f"Rows : {df.shape[0]}")

st.write(f"Columns : {df.shape[1]}")

# ==========================================
# ENCODE CATEGORICAL COLUMNS
# ==========================================

df_encoded = df.copy()

categorical_cols = ['sex', 'smoker', 'region']

for col in categorical_cols:

    df_encoded[col] = label_encoders[col].transform(
        df_encoded[col]
    )

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df_encoded.drop("charges", axis=1)

y = df_encoded["charges"]

# ==========================================
# SCALE FEATURES
# ==========================================

X_scaled = scaler.transform(X)

# ==========================================
# MODEL PREDICTIONS
# ==========================================

y_pred = model.predict(X_scaled)

# ==========================================
# EVALUATION METRICS
# ==========================================

r2 = r2_score(y, y_pred)

mae = mean_absolute_error(y, y_pred)

mse = mean_squared_error(y, y_pred)

rmse = np.sqrt(mse)

# ==========================================
# DISPLAY METRICS
# ==========================================

st.header("📈 Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "R2 Score",
    f"{r2:.2f}"
)

col2.metric(
    "MAE",
    f"{mae:.2f}"
)

col3.metric(
    "MSE",
    f"{mse:.2f}"
)

col4.metric(
    "RMSE",
    f"{rmse:.2f}"
)

# ==========================================
# ACTUAL VS PREDICTED GRAPH
# ==========================================

st.header("📉 Actual vs Predicted Charges")

fig1, ax1 = plt.subplots(figsize=(8, 5))

ax1.scatter(y, y_pred)

ax1.set_xlabel("Actual Charges")

ax1.set_ylabel("Predicted Charges")

ax1.set_title("Actual vs Predicted Charges")

st.pyplot(fig1)

# ==========================================
# FEATURE IMPORTANCE GRAPH
# ==========================================

st.header("📌 Feature Importance")

importance = model.feature_importances_

feature_names = X.columns

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

fig2, ax2 = plt.subplots(figsize=(8, 5))

ax2.bar(
    importance_df["Feature"],
    importance_df["Importance"]
)

ax2.set_xlabel("Features")

ax2.set_ylabel("Importance")

ax2.set_title("Feature Importance")

plt.xticks(rotation=45)

st.pyplot(fig2)

# ==========================================
# PREDICTION SECTION
# ==========================================

st.header("💰 Predict Insurance Charges")

# ==========================================
# USER INPUTS
# ==========================================

age = st.slider(
    "Age",
    min_value=18,
    max_value=100,
    value=25,
    key="age_slider"
)

sex = st.selectbox(
    "Sex",
    ["male", "female"],
    key="sex_select"
)

bmi = st.slider(
    "BMI",
    min_value=10.0,
    max_value=50.0,
    value=25.0,
    key="bmi_slider"
)

children = st.slider(
    "Children",
    min_value=0,
    max_value=5,
    value=0,
    key="children_slider"
)

smoker = st.selectbox(
    "Smoker",
    ["yes", "no"],
    key="smoker_select"
)

region = st.selectbox(
    "Region",
    [
        "southwest",
        "southeast",
        "northwest",
        "northeast"
    ],
    key="region_select"
)

# ==========================================
# ENCODE USER INPUTS
# ==========================================

sex_encoded = label_encoders['sex'].transform([sex])[0]

smoker_encoded = label_encoders['smoker'].transform([smoker])[0]

region_encoded = label_encoders['region'].transform([region])[0]

# ==========================================
# CREATE INPUT ARRAY
# ==========================================

input_data = np.array([[
    age,
    sex_encoded,
    bmi,
    children,
    smoker_encoded,
    region_encoded
]])

# ==========================================
# SCALE INPUT DATA
# ==========================================

input_data = scaler.transform(input_data)

# ==========================================
# PREDICT BUTTON
# ==========================================

if st.button(
    "Predict Charges",
    key="predict_button"
):

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Insurance Charges: ₹ {prediction[0]:,.2f}"
    )