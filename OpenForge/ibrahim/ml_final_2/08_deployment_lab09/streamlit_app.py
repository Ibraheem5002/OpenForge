# Lab 09: Streamlit frontend for the saved Iris model
# Run: streamlit run streamlit_app.py
import streamlit as st
import joblib
import pandas as pd

model = joblib.load("iris_model.joblib")
st.title("Iris Flower Prediction")

sepal_length = st.number_input("Sepal length (cm)", 0.0, 10.0, 5.1)
sepal_width = st.number_input("Sepal width (cm)", 0.0, 10.0, 3.5)
petal_length = st.number_input("Petal length (cm)", 0.0, 10.0, 1.4)
petal_width = st.number_input("Petal width (cm)", 0.0, 10.0, 0.2)

if st.button("Predict"):
    features = pd.DataFrame([[
        sepal_length, sepal_width, petal_length, petal_width
    ]], columns=[
        "sepal length (cm)", "sepal width (cm)",
        "petal length (cm)", "petal width (cm)"
    ])
    result = int(model.predict(features)[0])
    st.success(["Setosa", "Versicolor", "Virginica"][result])
