# ============================================
# STUDENT PERFORMANCE DASHBOARD
# Streamlit Dashboard for ML Project
# ============================================

# Run using:
# streamlit run dashboard.py

# ============================================
# IMPORT LIBRARIES
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# ============================================
# TITLE
# ============================================

st.title("🎓 Student Performance Prediction Dashboard")

st.markdown("---")

# ============================================
# LOAD DATASET
# ============================================

@st.cache_data
def load_data():
    df = pd.read_csv("student_performance.csv")
    return df

df = load_data()

# ============================================
# DATA CLEANING
# ============================================

df.drop_duplicates(inplace=True)

# ============================================
# SIDEBAR
# ============================================

st.sidebar.header("Dashboard Navigation")

section = st.sidebar.radio(
    "Go To",
    [
        "Dataset Overview",
        "EDA Visualizations",
        "Model Training",
        "Student Prediction"
    ]
)

# ============================================
# DATASET OVERVIEW
# ============================================

if section == "Dataset Overview":

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("First 5 Rows")

    st.dataframe(df.head())

    st.subheader("Dataset Information")

    st.write(df.describe())

# ============================================
# EDA VISUALIZATION
# ============================================

elif section == "EDA Visualizations":

    st.header(" Exploratory Data Analysis")

    # ----------------------------------------
    # Study Hours vs Final Grade
    # ----------------------------------------

    st.subheader("Study Hours vs Final Grade")

    fig1, ax1 = plt.subplots(figsize=(6,4))

    ax1.scatter(df["StudyHours"], df["FinalGrade"])

    ax1.set_xlabel("Study Hours")
    ax1.set_ylabel("Final Grade")
    ax1.set_title("Study Hours vs Final Grade")

    st.pyplot(fig1)

    # ----------------------------------------
    # Attendance vs Final Grade
    # ----------------------------------------

    st.subheader("Attendance vs Final Grade")

    fig2, ax2 = plt.subplots(figsize=(6,4))

    ax2.scatter(df["Attendance"], df["FinalGrade"])

    ax2.set_xlabel("Attendance")
    ax2.set_ylabel("Final Grade")
    ax2.set_title("Attendance vs Final Grade")

    st.pyplot(fig2)

    # ----------------------------------------
    # Final Grade Distribution
    # ----------------------------------------

    st.subheader("Final Grade Distribution")

    fig3, ax3 = plt.subplots(figsize=(6,4))

    df["FinalGrade"].value_counts().plot(
        kind='bar',
        ax=ax3
    )

    ax3.set_xlabel("Final Grade")
    ax3.set_ylabel("Count")
    ax3.set_title("Final Grade Distribution")

    st.pyplot(fig3)

# ============================================
# MODEL TRAINING
# ============================================

elif section == "Model Training":

    st.header(" Model Training & Evaluation")

    # Features and Target

    X = df.drop(["FinalGrade", "ExamScore"], axis=1)
    y = df["FinalGrade"]

    # Train Test Split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Feature Scaling

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train Model

    model = LogisticRegression()

    model.fit(X_train, y_train)

    # Prediction

    y_pred = model.predict(X_test)

    # Accuracy

    accuracy = accuracy_score(y_test, y_pred)

    st.subheader("Model Accuracy")

    st.success(f"Accuracy: {accuracy:.2f}")

    # Confusion Matrix

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    st.write(cm)

# ============================================
# STUDENT PREDICTION
# ============================================

elif section == "Student Prediction":

    st.header(" Predict Student Final Grade")

    X = df.drop(["FinalGrade", "ExamScore"], axis=1)
    y = df["FinalGrade"]

    # Train Model Again

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression()

    model.fit(X_train, y_train)

    st.subheader("Enter Student Details")

    # ========================================
    # INPUT FIELDS
    # ========================================

    input_data = []

    for col in X.columns:

        value = st.number_input(
            f"Enter {col}",
            value=0.0
        )

        input_data.append(value)

    # ========================================
    # PREDICT BUTTON
    # ========================================

    if st.button("Predict Final Grade"):

        student_df = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        student_scaled = scaler.transform(student_df)

        prediction = model.predict(student_scaled)

        st.success(f"Predicted Final Grade: {prediction[0]}")

# ============================================
# FOOTER
# ============================================

st.markdown("---")
st.markdown("Developed using Streamlit + Machine Learning")