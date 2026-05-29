import streamlit as st
import numpy as np
import joblib
import pandas as pd

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="AI Car Valuation",
    page_icon="🚘",
    layout="wide"
)

# =========================
# LOAD MODEL
# =========================

model = joblib.load(
    "models/adaboost_model.pkl"
)

encoders = joblib.load(
    "models/label_encoders.pkl"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.stApp{
    background-color:black;
}

.main-title{
    font-size:42px;
    font-weight:bold;
    color:white;
}

.sub-title{
    color:white;
    font-size:18px;
    margin-bottom:20px;
}

.metric-box{
    background:blue;
    padding:20px;
    border-radius:12px;
    box-shadow:0px 2px 8px rgba(0,0,0,0.08);
    text-align:center;
}

.sidebar .sidebar-content{
    background-color:#111827;
}

</style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================

st.markdown("""
<div class="main-title">
🚘 AI Car Valuation System
</div>

<div class="sub-title">
Predict resale value of cars using AdaBoost Regressor
</div>
""", unsafe_allow_html=True)

# =========================
# SIDEBAR INPUTS
# =========================

st.sidebar.header("Enter Car Details")

year = st.sidebar.slider(
    "Manufacturing Year",
    2000,
    2025,
    2018
)

km_driven = st.sidebar.number_input(
    "Kilometers Driven",
    min_value=0,
    value=50000
)

fuel = st.sidebar.selectbox(
    "Fuel Type",
    encoders["fuel"].classes_
)

seller_type = st.sidebar.selectbox(
    "Seller Type",
    encoders["seller_type"].classes_
)

transmission = st.sidebar.selectbox(
    "Transmission",
    encoders["transmission"].classes_
)

owner = st.sidebar.selectbox(
    "Owner Type",
    encoders["owner"].classes_
)

# =========================
# PREDICTION BUTTON
# =========================

predict_button = st.sidebar.button(
    "Predict Price",
    use_container_width=True
)



# =========================
# PREDICTION
# =========================

if predict_button:

    current_year = 2025

    car_age = current_year - year

    fuel_encoded = encoders[
        "fuel"
    ].transform([fuel])[0]

    seller_encoded = encoders[
        "seller_type"
    ].transform([seller_type])[0]

    transmission_encoded = encoders[
        "transmission"
    ].transform([transmission])[0]

    owner_encoded = encoders[
        "owner"
    ].transform([owner])[0]

    # IMPORTANT:
    # Feature order must match training.py

    sample = np.array([[

        km_driven,

        fuel_encoded,

        seller_encoded,

        transmission_encoded,

        owner_encoded,

        car_age

    ]])

    prediction = model.predict(
        sample
    )[0]

    lower_range = prediction * 0.90
    upper_range = prediction * 1.10

    # =========================
    # METRICS
    # =========================

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Estimated Price",
            f"₹ {prediction:,.0f}"
        )

    with col2:

        st.metric(
            "Car Age",
            f"{car_age} Years"
        )

    with col3:

        if prediction >= 800000:

            segment = "Premium"

        elif prediction >= 400000:

            segment = "Mid Range"

        else:

            segment = "Budget"

        st.metric(
            "Market Segment",
            segment
        )

    st.write("")

    # =========================
    # PRICE RANGE
    # =========================

    st.subheader("Estimated Market Range")

    st.info(
        f"₹ {lower_range:,.0f}  —  ₹ {upper_range:,.0f}"
    )

    # =========================
    # VEHICLE INSIGHTS
    # =========================

    st.subheader("Vehicle Insights")

    insights = []

    if km_driven > 100000:
        insights.append(
            "High kilometers driven may reduce resale value."
        )

    if transmission == "Automatic":
        insights.append(
            "Automatic cars generally retain higher resale value."
        )

    if fuel == "Diesel":
        insights.append(
            "Diesel vehicles are preferred for long-distance driving."
        )

    if car_age > 10:
        insights.append(
            "Older vehicles may experience higher depreciation."
        )

    if len(insights) == 0:
        insights.append(
            "Vehicle condition appears balanced for resale."
        )

    for item in insights:

        st.write("✅", item)

    st.success(
        "Prediction Generated Successfully"
    )