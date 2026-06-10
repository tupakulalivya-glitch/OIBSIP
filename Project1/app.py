# -*- coding: utf-8 -*-
"""
Created on Mon Jun  8 12:33:02 2026

@author: TUPAKULA LIKHITHA
"""
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("spam.csv", encoding="latin-1")

# Keep only first two columns
df = df.iloc[:, :2]
df.columns = ["label", "message"]

# Convert labels to numbers
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Features and target
X = df["message"]
y = df["label"]

# Convert text to numerical data
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Calculate accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Streamlit UI
st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Spam Email Detection System")
st.write(f"**Model Accuracy:** {accuracy:.2%}")

st.markdown("---")

email = st.text_area(
    "Enter Email Message",
    height=150,
    placeholder="Type or paste an email message here..."
)

if st.button("Check Email"):
    if email.strip():
        email_vector = vectorizer.transform([email])
        prediction = model.predict(email_vector)

        if prediction[0] == 1:
            st.error("⚠️ Spam Email Detected")
        else:
            st.success("✅ Not Spam Email")
    else:
        st.warning("Please enter an email message.")