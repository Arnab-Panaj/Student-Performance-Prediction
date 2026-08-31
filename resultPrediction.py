# ============================================
# STUDENT PERFORMANCE PREDICTION SYSTEM
# ============================================

# --------------------------------------------
# Import Libraries
# --------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# --------------------------------------------
# Load Dataset
# --------------------------------------------

df = pd.read_csv("student_performance.csv")

# --------------------------------------------
# Show First 5 Rows
# --------------------------------------------

print("\nFIRST 5 ROWS")
print(df.head())

# --------------------------------------------
# Dataset Information
# --------------------------------------------

print("\nDATASET INFO")
print(df.info())

# --------------------------------------------
# Check Missing Values
# --------------------------------------------

print("\nMISSING VALUES")
print(df.isnull().sum())

# --------------------------------------------
# Remove Duplicate Rows
# --------------------------------------------

df.drop_duplicates(inplace=True)

print("\nDATASET SHAPE AFTER REMOVING DUPLICATES")
print(df.shape)

# ============================================
# EXPLORATORY DATA ANALYSIS (EDA)
# ============================================

# --------------------------------------------
# Study Hours vs Final Grade
# --------------------------------------------

plt.figure(figsize=(6,4))

plt.scatter(df["StudyHours"], df["FinalGrade"])

plt.xlabel("Study Hours")
plt.ylabel("Final Grade")
plt.title("Study Hours vs Final Grade")

plt.show()

# --------------------------------------------
# Attendance vs Final Grade
# --------------------------------------------

plt.figure(figsize=(6,4))

plt.scatter(df["Attendance"], df["FinalGrade"])

plt.xlabel("Attendance")
plt.ylabel("Final Grade")
plt.title("Attendance vs Final Grade")

plt.show()

# --------------------------------------------
# Final Grade Distribution
# --------------------------------------------

plt.figure(figsize=(6,4))

df["FinalGrade"].value_counts().plot(kind='bar')

plt.xlabel("Final Grade")
plt.ylabel("Count")
plt.title("Final Grade Distribution")

plt.show()

# ============================================
# FEATURES AND TARGET
# ============================================

# Independent Variables (X)

X = df.drop(["FinalGrade", "ExamScore"], axis=1)

# Dependent Variable (y)

y = df["FinalGrade"]

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ============================================
# FEATURE SCALING
# ============================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# ============================================
# TRAIN MODEL
# ============================================

model = LogisticRegression()

model.fit(X_train, y_train)

# ============================================
# PREDICTION
# ============================================

y_pred = model.predict(X_test)

# ============================================
# MODEL ACCURACY
# ============================================

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY")
print("Accuracy:", accuracy)

# ============================================
# CONFUSION MATRIX
# ============================================

cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX")
print(cm)

# ============================================
# SINGLE STUDENT PREDICTION
# ============================================

# Example Student Data

student_data = pd.DataFrame([[
    5,
    85,
    1,
    1,
    1,
    1,
    0,
    20,
    2,
    5,
    1,
    80,
    1,
    2
]], columns=X.columns)

# Scale Input Data

student_data = scaler.transform(student_data)

# Predict Final Grade

prediction = model.predict(student_data)

print("\nPREDICTED FINAL GRADE")
print(prediction[0])