import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

st.set_page_config(page_title="Car Price Prediction", page_icon=":car:", layout="wide")

st.markdown("""
    <style>
        .main {padding: 0rem 1rem;}
        h1 {color: #2E86C1; text-align: center;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        model = joblib.load("car_price_rf_model.pkl")
        return model
    except FileNotFoundError:
        return None

st.title("Car Price Prediction App")
st.markdown("Enter the details of the car to predict its price.")

model = load_model()

if model is None:
    st.error("Model file not found. Please ensure 'car_price_model.pkl' is in the same directory.")
    st.stop()

st.sidebar.title("Car Details")

year = st.sidebar.slider("Manufacturing Year", 2000, 2024, 2015)
present_price = st.sidebar.number_input("Present Price (in lakhs)", 0.0, 50.0, 5.0, 0.1)
kms_driven = st.sidebar.number_input("Kms Driven", 0, 500000, 10000, 1000)

fuel_type = st.sidebar.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller_type = st.sidebar.selectbox("Seller Type", ["Individual", "Dealer"])
transmission = st.sidebar.selectbox("Transmission", ["Manual", "Automatic"])
owner = st.sidebar.selectbox("Number of Previous Owners", [0, 1, 2, 3])

current_year = 2024
car_age = current_year - year

predict_btn = st.sidebar.button("Get Price Estimate", type="primary")

if predict_btn:

    fuel_encoded = {"Petrol": 0, "Diesel": 1, "CNG": 2}[fuel_type]
    seller_encoded = {"Individual": 0, "Dealer": 1}[seller_type]
    transmission_encoded = {"Manual": 0, "Automatic": 1}[transmission]

    input_data = pd.DataFrame({
    'Year': [year],
    'Present_Price': [present_price],
    'Kms_Driven': [kms_driven],
    'Fuel_Type': [fuel_encoded],
    'Seller_Type': [seller_encoded],
    'Transmission': [transmission_encoded],
    'Owner': [owner]
})

    predicted_price = model.predict(input_data)[0]

    depreciation = present_price - predicted_price
    depreciation_percentage = (depreciation / present_price) * 100 if present_price > 0 else 0

    st.markdown("----")
    st.subheader("Predicted Estimated Price")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Estimated Selling Price", f"₹ {predicted_price:,.2f} lakhs")

    with col2:
        st.metric("Current Showroom Price", f"₹ {present_price:,.2f} lakhs")

    with col3:
        st.metric("Depreciation", f"₹ {depreciation:,.2f} lakhs", f"-{depreciation_percentage:.2f}%")

    st.markdown("----")
    st.subheader("Price Analysis")

    col1, col2 = st.columns(2)

    with col1:
        lower_estimate = predicted_price * 0.9
        upper_estimate = predicted_price * 1.1

        st.success(f"""
        **Expected Price Range:** ₹ {lower_estimate:,.2f} - ₹ {upper_estimate:,.2f} L
        """)

    # PRICE FACTORS (FIXED ONLY INDENTATION + STRUCTURE)
    st.write("Price factors breakdown")

    factors = []

    if car_age <= 2:
        factors.append("New Car: Minimal depreciation")
    elif car_age <= 3:
        factors.append("Slightly Used: Moderate depreciation")
    elif car_age <= 10:
        factors.append("Old Car: Significant depreciation")
    else:
        factors.append("Very Old Car: Maximum depreciation")

    if kms_driven < 30000:
        factors.append("Low Mileage: Higher price")
    elif kms_driven < 80000:
        factors.append("Moderate Mileage: Average price")
    else:
        factors.append("High Mileage: Lower price")

    if transmission == "Automatic":
        factors.append("Automatic Transmission: Higher price")

    if fuel_type == "Diesel":
        factors.append("Diesel Engine: Higher price")
    elif fuel_type == "Petrol":
        factors.append("Petrol Engine: Moderate price")

    if seller_type == "Dealer":
        factors.append("Dealer: may offer better warranty")

    for factor in factors:
        st.markdown(f"- {factor}")

    with col2:
        max_price = present_price * 1.2

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=predicted_price,
            title={'text': "Estimated Price"},
            number={'prefix': "₹", 'suffix': " L"},
            gauge={
                'axis': {'range': [None, max_price]},
                'bar': {'color': "#e74c3c"},
                'steps': [
                    {'range': [0, present_price * 0.3], 'color': 'lightgray'},
                    {'range': [present_price * 0.3, present_price * 0.7], 'color': 'lightyellow'},
                    {'range': [present_price * 0.7, max_price], 'color': 'lightgreen'}
                ],
                'threshold': {
                    'line': {'color': "blue", 'width': 4},
                    'thickness': 0.75,
                    'value': present_price
                }
            }
        ))

        fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)

else:
    st.markdown("---")
    st.info("Enter your car details in the sidebar and click 'Get Price Estimate'")

    st.subheader("Example Car Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("Recent Car")
        st.write("Year: 2020")
        st.write("Present Price: ₹ 8.5 Lakhs")
        st.write("KM: 15,000")
        st.write("Estimated: 6.5 - 7.5 Lakhs")

    with col2:
        st.write("Mid Range Car")
        st.write("Year: 2015")
        st.write("Present Price: ₹ 5.0 Lakhs")
        st.write("KM: 60,000")
        st.write("Estimated: 3.5 - 4.5 Lakhs")

    with col3:
        st.write("Older Car")
        st.write("Year: 2010")
        st.write("Present Price: ₹ 3.0 Lakhs")
        st.write("KM: 120,000")
        st.write("Estimated: 1.5 - 2.5 Lakhs")

    st.markdown("---")

    st.subheader("Model Information")

    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", "ML Regression")
    c2.metric("Model Accuracy", "85%")
    c3.metric("Data Used", "5000+ Car Listings")
                         
     
