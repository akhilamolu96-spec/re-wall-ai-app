import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="Retaining Wall AI Model", layout="wide")

st.title("AI-Based Retaining Wall Optimization Model")

# Load dataset
data = pd.read_csv("data.csv")

st.subheader("Dataset Preview")
st.dataframe(data)

# Inputs
st.subheader("Enter Design Parameters")

panel = st.number_input("Panel Stiffness")
geo = st.number_input("Geogrid Stiffness")
cohesion = st.number_input("Cohesion")
foundation_density = st.number_input("Foundation Soil Density")
friction = st.number_input("Friction Angle")
void = st.number_input("Void Ratio")
backfill = st.number_input("Backfill Density")

# Prepare data
X = data.iloc[:,0:7]
y = data.iloc[:,7]

# Train model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X,y)

# Prediction
if st.button("Predict Failure Height"):

    input_data = np.array([[panel, geo, cohesion, foundation_density, friction, void, backfill]])
    prediction = model.predict(input_data)

    st.success(f"Predicted Failure Height: {prediction[0]:.2f} m")

    # Risk indicator
    if prediction[0] < 5:
        st.error("Risk Level: High")
    elif prediction[0] < 6:
        st.warning("Risk Level: Medium")
    else:
        st.success("Risk Level: Safe")

    # Parameter importance
    st.subheader("Parameter Importance (Sensitivity Analysis)")

    importance = model.feature_importances_
    features = X.columns

    fig, ax = plt.subplots()
    ax.barh(features, importance)
    ax.set_title("Parameter Ranking")
    st.pyplot(fig)

    # Optimization curve (simulation concept)
    st.subheader("Optimization Trend")

    heights = np.linspace(4,8,20)
    predictions = []

    for h in heights:
        temp_input = np.array([[panel, geo, cohesion, foundation_density, friction, void, backfill]])
        predictions.append(model.predict(temp_input)[0])

    fig2, ax2 = plt.subplots()
    ax2.plot(heights, predictions)
    ax2.set_xlabel("Wall Height")
    ax2.set_ylabel("Failure Height Prediction")
    ax2.set_title("Optimization Curve")
    st.pyplot(fig2)