import streamlit as st
import pandas as pd
import pickle
from PIL import Image

# ---------------- LOAD FILES ----------------
model = pickle.load(open("logrmodel.save", "rb"))
sc = pickle.load(open("scalermodel.save", "rb"))
le = pickle.load(open("label.save", "rb"))

# ---------------- PREDICT FUNCTION ----------------
def predict(input_data):

    feature_cols = ['Gender', 'Age', 'EstimatedSalary']
    input_h = pd.DataFrame([input_data], columns=feature_cols)

    # label encode
    input_h['Gender'] = le.transform(input_h['Gender'])

    # scale
    scaled_input = sc.transform(input_h)

    # predict
    return model.predict(scaled_input)[0]

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Prediction",
    page_icon="🧠",
    layout="centered"
)

# ---------------- IMAGE ----------------
image = Image.open("img/img.jpg")   # change image name if needed
st.image(image, use_container_width=True)

# ---------------- TITLE ----------------
st.title(" Customer Purchase Prediction")


st.write("Enter customer details below:")

# ---------------- INPUTS ----------------
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", min_value=18, max_value=100)
salary = st.number_input("Estimated Salary", min_value=0)

# ---------------- BUTTON ----------------
if st.button("🔍 Predict"):

    input_data = [gender, age, salary]
    result = predict(input_data)

    if result == 1:
        st.success("✅ Customer will BUY the product")
        st.balloons()
    else:
        st.error("❌ Customer will NOT buy the product")
