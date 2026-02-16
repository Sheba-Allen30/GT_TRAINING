import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Global-Tech Predictive Maintenance", layout="wide")

st.title("⚙️ Global-Tech Predictive Maintenance Dashboard")
st.markdown("Real-Time Health Score & Failure Probability")

# -------------------------------------------------------
# LOAD & TRAIN MODEL AUTOMATICALLY
# -------------------------------------------------------
@st.cache_resource
def train_model():
    df = pd.read_csv("globaltech_machinery_logs_P1.csv")


    # Feature Engineering
    df['Rolling_Avg_Temp'] = df.groupby('Machine_ID')['Avg_Temperature'] \
        .transform(lambda x: x.rolling(3, min_periods=1).mean())

    df['Stress_Index'] = df['Torque_Nm'] * df['Vibration_Level']
    df['Usage_Intensity'] = df['Working_Hours_Total'] / (df['Last_Service_Days'] + 1)

    fault_counts = df['Fault_Code'].value_counts().to_dict()
    df['Fault_Frequency'] = df['Fault_Code'].map(fault_counts)

    X = df.drop(['Failure_Status', 'Machine_ID', 'Sensor_Read_Date'], axis=1)
    y = df['Failure_Status']

    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocess = ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features)
    ])

    model = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        class_weight="balanced_subsample",
        n_jobs=-1
    )

    pipe = Pipeline([
        ("preprocess", preprocess),
        ("model", model)
    ])

    pipe.fit(X, y)

    return pipe, fault_counts


pipe, fault_map = train_model()

# -------------------------------------------------------
# SIDEBAR INPUTS
# -------------------------------------------------------
st.sidebar.header("🔧 Real-Time Sensor Inputs")

machine_model = st.sidebar.selectbox("Machine Model", ["Model_A","Model_B","Model_C"])
operator = st.sidebar.selectbox("Operator Experience", ["Junior","Mid","Senior"])
fault_code = st.sidebar.selectbox("Fault Code", list(fault_map.keys()))

temperature = st.sidebar.slider("Temperature (°C)", 20.0, 120.0, 60.0)
vibration = st.sidebar.slider("Vibration Level", 0.0, 10.0, 3.0)
rot_speed = st.sidebar.slider("Rotating Speed (RPM)", 500, 5000, 2000)
voltage = st.sidebar.slider("Voltage Fluctuation", 0.0, 5.0, 1.0)
torque = st.sidebar.slider("Torque (Nm)", 10.0, 500.0, 200.0)
oil = st.sidebar.slider("Oil Viscosity", 0.0, 100.0, 50.0)
humidity = st.sidebar.slider("Ambient Humidity (%)", 10.0, 100.0, 40.0)
service_days = st.sidebar.slider("Days Since Last Service", 0, 365, 30)
working_hours = st.sidebar.slider("Total Working Hours", 0, 50000, 10000)

stress_index = torque * vibration
usage_intensity = working_hours / (service_days + 1)
rolling_avg = temperature
fault_freq = fault_map.get(fault_code, 1)

input_data = pd.DataFrame({
    "Machine_Model":[machine_model],
    "Operator_Experience":[operator],
    "Fault_Code":[fault_code],
    "Avg_Temperature":[temperature],
    "Vibration_Level":[vibration],
    "Rotating_Speed":[rot_speed],
    "Voltage_Fluctuation":[voltage],
    "Torque_Nm":[torque],
    "Oil_Viscosity":[oil],
    "Ambient_Humidity":[humidity],
    "Last_Service_Days":[service_days],
    "Working_Hours_Total":[working_hours],
    "Rolling_Avg_Temp":[rolling_avg],
    "Stress_Index":[stress_index],
    "Usage_Intensity":[usage_intensity],
    "Fault_Frequency":[fault_freq]
})

# -------------------------------------------------------
# PREDICTION
# -------------------------------------------------------
if st.button("🚀 Run Prediction"):

    probability = pipe.predict_proba(input_data)[0][1]
    health_score = round((1 - probability) * 100, 2)

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Failure Probability (%)", round(probability*100,2))
    with col2:
        st.metric("Health Score (%)", health_score)

    if probability > 0.6:
        st.error("⚠️ HIGH FAILURE RISK")
    elif probability > 0.35:
        st.warning("⚠️ Moderate Risk")
    else:
        st.success("✅ Machine Operating Normally")
