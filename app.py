"""Streamlit app: predict a player's engagement level.

Run:  streamlit run app.py   (train first with: python train.py)
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "models" / "engagement_model.joblib"

st.set_page_config(page_title="Player Engagement Predictor", page_icon="🎮")
st.title("🎮 Player Engagement Predictor")
st.caption("Random forest model that predicts Low / Medium / High engagement from player behaviour.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run `python train.py` first.")
    st.stop()
model = joblib.load(MODEL_PATH)

c1, c2 = st.columns(2)
with c1:
    age = st.slider("Age", 15, 49, 25)
    gender = st.selectbox("Gender", ["Male", "Female"])
    location = st.selectbox("Location", ["USA", "Europe", "Asia", "Other"])
    genre = st.selectbox("Game genre", ["Action", "RPG", "Simulation", "Sports", "Strategy"])
    difficulty = st.selectbox("Game difficulty", ["Easy", "Medium", "Hard"])
with c2:
    sessions = st.slider("Sessions per week", 0, 19, 8)
    duration = st.slider("Average session (minutes)", 10, 179, 90)
    playtime = st.slider("Play time (hours/day)", 0.0, 24.0, 6.0)
    purchases = st.radio("Makes in-game purchases", [0, 1], format_func=lambda v: "Yes" if v else "No")
    level = st.slider("Player level", 1, 99, 40)
    achievements = st.slider("Achievements unlocked", 0, 60, 15)

player = pd.DataFrame([{
    "Age": age, "PlayTimeHours": playtime, "InGamePurchases": purchases,
    "SessionsPerWeek": sessions, "AvgSessionDurationMinutes": duration,
    "PlayerLevel": level, "AchievementsUnlocked": achievements,
    "Gender": gender, "Location": location, "GameGenre": genre, "GameDifficulty": difficulty,
}])
proba = pd.Series(model.predict_proba(player)[0], index=model.classes_)[["Low", "Medium", "High"]]
pred = proba.idxmax()

st.metric("Predicted engagement", pred, f"{proba[pred]:.0%} confidence")
st.bar_chart(proba)
if pred == "Low":
    st.warning("Retention idea: offer an easier mode or a returning-player reward.")
elif pred == "High":
    st.success("Retention idea: invite to events, betas or a loyalty programme.")
