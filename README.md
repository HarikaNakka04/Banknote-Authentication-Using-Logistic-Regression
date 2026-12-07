
# Banknote Authentication Using Logistic Regression

## Project Overview
This project uses Logistic Regression to classify banknotes as Genuine or Forged based on their extracted numerical features.

The model analyzes statistical features obtained from banknote images using Wavelet Transform.

## Problem Statement
Identifying forged banknotes is important for preventing financial fraud.

Manual verification can be time-consuming. This project develops a machine learning model that automatically classifies banknotes as genuine or forged using numerical image features.

## Objectives
- Understand the Banknote Authentication dataset.
- Perform data cleaning and preprocessing.
- Analyze the relationship between input features and banknote authenticity.
- Apply Logistic Regression.
- Evaluate model performance.
- Predict whether a banknote is genuine or forged.

## Dataset

Dataset: Banknote Authentication Dataset

### Input Features
- Variance
- Skewness
- Curtosis
- Entropy

### Target Variable
- Class
  - 0: Genuine
  - 1: Forged

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Algorithm
Logistic Regression

## Project Workflow
1. Import required libraries.
2. Load the Banknote Authentication dataset.
3. Perform data cleaning.
4. Perform Exploratory Data Analysis.
5. Separate input features and target variable.
6. Split the dataset into training and testing sets.
7. Apply feature scaling using StandardScaler.
8. Train the Logistic Regression model.
9. Make predictions.
10. Evaluate using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
11. Save the trained model.
12. Deploy the model using Streamlit.

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## Project Structure

Banknote-Authentication/
│
├── dataset/
│   └── BankNote_Authentication.csv
│
├── models/
│   └── banknote_model.pkl
│
├── app.py
├── requirements.txt
└── README.md

## Installation

Install the required libraries:

pip install -r requirements.txt

## Run the Application

streamlit run app.py

## Expected Output

The application accepts four numerical features and predicts whether the banknote is Genuine or Forged.

## Conclusion

This project demonstrates how Logistic Regression can be used for binary classification to identify genuine and forged banknotes.

It provides a simple machine learning approach to banknote authentication using statistical image features.
