import streamlit as st
import joblib
import os
import pandas as pd

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Ticket Intelligence",
    page_icon="🎫",
    layout="wide"
)

# ---------------- LOAD MODELS ----------------
model = joblib.load("topic_model.pkl")
priority_model = joblib.load("priority_model.pkl")
tfidf = joblib.load("tfidf.pkl")
le = joblib.load("label_encoder.pkl")
priority_le = joblib.load("priority_encoder.pkl")

# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- HEADER ----------------
st.markdown("""
    <h1 style='text-align: center; color: #4CAF50;'>
        🎫  Ticket Intelligence System
    </h1>
    <p style='text-align: center; color: gray;'>
        Classify and prioritize support tickets using Machine Learning
    </p>
""", unsafe_allow_html=True)

st.divider()

# ---------------- LAYOUT ----------------
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 📝 Ticket Input")

    ticket = st.text_area(
        "Describe your issue",
        height=160,
        placeholder="e.g. Unable to login, password reset not working..."
    )

    predict_btn = st.button(" Predict Ticket")

with col2:
    st.markdown("###  Result")

    category_box = st.empty()
    priority_box = st.empty()

# ---------------- BADGE FUNCTION ----------------
def badge(text, color):
    return f"""
    <div style="
        padding:12px;
        border-radius:10px;
        background-color:{color};
        color:white;
        font-weight:bold;
        text-align:center;
        margin-top:10px;
    ">
        {text}
    </div>
    """

# ---------------- PREDICTION ----------------
if predict_btn:
    if ticket:

        vec = tfidf.transform([ticket])

        topic = le.inverse_transform(model.predict(vec))[0]
        priority = priority_le.inverse_transform(priority_model.predict(vec))[0]

        st.success("Prediction Completed!")

        category_box.markdown(
            badge(f" Category: {topic}", "#4CAF50"),
            unsafe_allow_html=True
        )

        color = "#F44336" if priority == "High" else "#FF9800" if priority == "Medium" else "#2196F3"

        priority_box.markdown(
            badge(f" Priority: {priority}", color),
            unsafe_allow_html=True
        )

        st.session_state.history.append({
            "Ticket": ticket,
            "Category": topic,
            "Priority": priority
        })

    else:
        st.error("Please enter a ticket")
