
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Page configuration
st.set_page_config(
    page_title="Banknote Authentication",
    page_icon="💵",
    layout="centered"
)

st.title("💵 Banknote Authentication")
st.write("Genuine or Forged Banknote Prediction using Logistic Regression")

# File paths
DATASET_PATH = "dataset/BankNote_Authentication.csv"
MODEL_PATH = "models/banknote_model.pkl"

FEATURES = [
    "Variance",
    "Skewness",
    "Curtosis",
    "Entropy"
]

# Train model
@st.cache_resource
def train_model():

    data = pd.read_csv(DATASET_PATH)

    data.columns = data.columns.str.strip()

    # Check required columns
    required_columns = FEATURES + ["Class"]

    if not all(col in data.columns for col in required_columns):
        raise ValueError(
            "Dataset must contain Variance, Skewness, "
            "Curtosis, Entropy and Class columns."
        )

    data = data.drop_duplicates()
    data = data.dropna()

    X = data[FEATURES]
    y = data["Class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(random_state=42))
    ])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    return model, accuracy, report, cm


# Load or train model
if os.path.exists(MODEL_PATH):

    model = joblib.load(MODEL_PATH)

    st.success("Trained model loaded successfully!")

else:

    if not os.path.exists(DATASET_PATH):
        st.error(
            "Dataset not found. Please place "
            "BankNote_Authentication.csv inside the dataset folder."
        )
        st.stop()

    try:
        with st.spinner("Training Logistic Regression model..."):

            model, accuracy, report, cm = train_model()

        st.success("Model trained successfully!")

        st.subheader("Model Performance")

        st.write(f"Accuracy: {accuracy:.4f}")

        st.text("Classification Report")
        st.text(report)

        st.write("Confusion Matrix")
        st.write(cm)

    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()


# User input
st.subheader("Enter Banknote Features")

with st.form("banknote_form"):

    variance = st.number_input(
        "Variance",
        value=0.0,
        format="%.6f"
    )

    skewness = st.number_input(
        "Skewness",
        value=0.0,
        format="%.6f"
    )

    curtosis = st.number_input(
        "Curtosis",
        value=0.0,
        format="%.6f"
    )

    entropy = st.number_input(
        "Entropy",
        value=0.0,
        format="%.6f"
    )

    submit = st.form_submit_button("Predict Banknote")


if submit:

    input_data = pd.DataFrame([{
        "Variance": variance,
        "Skewness": skewness,
        "Curtosis": curtosis,
        "Entropy": entropy
    }])

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 0:
        st.success("✅ Genuine Banknote")

    else:
        st.error("❌ Forged Banknote")

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        st.write("Prediction Probabilities")

        for label, probability in zip(
            model.classes_,
            probabilities
        ):

            name = "Genuine" if label == 0 else "Forged"

            st.write(f"{name}: {probability:.2%}")
