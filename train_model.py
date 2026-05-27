# ==========================================
# RANDOM FOREST REGRESSOR TRAINING FILE
# ==========================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/insurance.csv")

print("\nDataset Loaded Successfully\n")

print(df.head())

# ==========================================
# ENCODE CATEGORICAL COLUMNS
# ==========================================

label_encoders = {}

categorical_cols = ['sex', 'smoker', 'region']

for col in categorical_cols:

    le = LabelEncoder()

    df[col] = le.fit_transform(df[col])

    label_encoders[col] = le

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop("charges", axis=1)

y = df["charges"]

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ==========================================
# BUILD MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,           # Maximum depth of trees
    min_samples_split=5,    # Minimum samples to split node
    min_samples_leaf=2,     # Minimum samples at leaf node
    random_state=42,
)

model.fit(X_train, y_train)

print("\nModel Trained Successfully")

# ==========================================
# PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# EVALUATION METRICS
# ==========================================

r2 = r2_score(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

print("\n========== MODEL PERFORMANCE ==========")

print(f"R2 Score : {r2:.4f}")

print(f"MAE      : {mae:.4f}")

print(f"MSE      : {mse:.4f}")

print(f"RMSE     : {rmse:.4f}")

# ==========================================
# SAVE MODEL FILES
# ==========================================

joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

joblib.dump(
    label_encoders,
    "models/label_encoders.pkl"
)

print("\nAll Files Saved Successfully")