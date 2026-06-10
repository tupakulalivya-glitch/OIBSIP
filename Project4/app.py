# -*- coding: utf-8 -*-
"""
Created on Mon Jun  8 13:08:13 2026

@author: TUPAKULA LIKHITHA
"""

import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("sales_model.pkl")

# Page Configuration
st.set_page_config(
    page_title="Sales Prediction",
    page_icon="📈",
    layout="centered"
)

# Title
st.title("📈 Sales Prediction using Machine Learning")

st.write("""
Enter the advertising budgets below and click **Predict Sales**
to estimate the expected sales.
""")

st.markdown("---")

# Input Fields
tv = st.text_input(
    "TV Advertising Budget",
    placeholder="Enter TV advertising budget"
)

radio = st.text_input(
    "Radio Advertising Budget",
    placeholder="Enter Radio advertising budget"
)

newspaper = st.text_input(
    "Newspaper Advertising Budget",
    placeholder="Enter Newspaper advertising budget"
)

# Prediction Button
if st.button("Predict Sales"):

    if tv == "" or radio == "" or newspaper == "":
        st.warning("Please enter all values.")
    else:
        try:
            input_data = pd.DataFrame({
                "TV": [float(tv)],
                "Radio": [float(radio)],
                "Newspaper": [float(newspaper)]
            })

            prediction = model.predict(input_data)

            st.success(
                f"Predicted Sales: {prediction[0]:.2f}"
            )

        except ValueError:
            st.error("Please enter valid numeric values only.")

st.markdown("---")
st.caption("Sales Prediction Project using Python, Scikit-Learn and Streamlit")