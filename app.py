import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.title("Student Performance Prediction")

np.random.seed(42)

df = pd.DataFrame({
    'Study_Hours': np.random.randint(1, 10, 100),
    'Attendance': np.random.randint(40, 101, 100),
    'Previous_Marks': np.random.randint(30, 101, 100)
})

score = (
    df['Study_Hours'] * 3 +
    df['Attendance'] * 0.2 +
    df['Previous_Marks'] * 0.4
)

df['Performance'] = np.where(
    score >= 45, 'Good',
    np.where(score >= 30, 'Average', 'Needs Improvement')
)

X = df[['Study_Hours', 'Attendance', 'Previous_Marks']]
y = df['Performance']

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

name = st.text_input("Student Name")
study = st.number_input("Study Hours", 1, 24, 5)
attendance = st.number_input("Attendance (%)", 0, 100, 80)
marks = st.number_input("Previous Marks", 0, 100, 70)

if st.button("Predict Performance"):
    student = pd.DataFrame({
        'Study_Hours': [study],
        'Attendance': [attendance],
        'Previous_Marks': [marks]
    })

    result = model.predict(student)
    st.success(f"{name or 'Student'}: {result[0]}")
