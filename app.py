
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Generate demo training data
@st.cache_resource
def train_model():
    np.random.seed(42)

    n = 2000

    area = np.random.randint(500, 4000, n)
    bedrooms = np.random.randint(1, 6, n)
    bathrooms = np.random.randint(1, 5, n)
    age = np.random.randint(0, 40, n)

    locations = np.random.randint(1, 6, n)

    price = (
        area * 3500
        + bedrooms * 500000
        + bathrooms * 300000
        - age * 20000
        + locations * 400000
        + np.random.normal(0, 300000, n)
    )

    data = pd.DataFrame({
        "Area": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Age": age,
        "Location": locations,
        "Price": price
    })

    X = data.drop("Price", axis=1)
    y = data["Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    score = r2_score(y_test, model.predict(X_test))

    return model, score


model, score = train_model()

# Application UI
st.title("🏠 House Price Prediction System")

st.write(
    "Enter your house details to estimate its price."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    area = st.number_input(
        "House Area (sq.ft)",
        min_value=500,
        max_value=10000,
        value=1500
    )

    bedrooms = st.selectbox(
        "Number of Bedrooms",
        [1, 2, 3, 4, 5]
    )

    bathrooms = st.selectbox(
        "Number of Bathrooms",
        [1, 2, 3, 4]
    )

with col2:
    age = st.slider(
        "House Age (Years)",
        0, 50, 5
    )

    location_names = {
        "Hyderabad": 5,
        "Vijayawada": 4,
        "Bhimavaram": 3,
        "Visakhapatnam": 4,
        "Other": 1
    }

    location = st.selectbox(
        "House Location",
        list(location_names.keys())
    )

if st.button("Predict House Price", type="primary"):

    input_data = pd.DataFrame([{
        "Area": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Age": age,
        "Location": location_names[location]
    }])

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed!")

    st.metric(
        "Estimated House Price",
        f"₹ {prediction:,.0f}"
    )

    st.info(
        "This is an educational demo prediction, "
        "not a real property valuation."
    )

st.divider()

st.subheader("Model Information")
st.write("Algorithm: Random Forest Regressor")
st.write(f"Demo test R² score: {score:.2f}")
st.caption(
    "Training data is synthetically generated. "
    "Replace it with real property data for meaningful predictions."
)
