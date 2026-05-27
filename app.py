import streamlit as st
import pickle
import numpy as np

# LOAD MODEL
with open("models/adaboost_classifier.pkl", "rb") as f:
    model = pickle.load(f)

# PAGE TITLE

st.title("Iris Flower Classification")

st.write("AdaBoost Classifier")

# HYPERPARAMETERS

st.subheader("Model Hyperparameters")

st.write("Base Estimator: Decision Stump")

st.write("Number of Estimators: 100")

st.write("Learning Rate: 0.5")
# USER INPUTS
sepal_length = st.slider("Sepal Length", 4.0, 8.0, 5.0)

sepal_width = st.slider("Sepal Width", 2.0, 5.0, 3.0)

petal_length = st.slider("Petal Length", 1.0, 7.0, 4.0)

petal_width = st.slider("Petal Width", 0.1, 3.0, 1.0)
# PREDICTION

if st.button("Predict Flower"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    prediction = model.predict(input_data)

    flower_names = ["Setosa", "Versicolor", "Virginica"]

    result = flower_names[prediction[0]]

    st.success(f"Predicted Flower: {result}")
