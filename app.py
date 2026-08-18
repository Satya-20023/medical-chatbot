"""Context-aware medical intake chatbot."""

from pathlib import Path

import joblib
import streamlit as st

from train import MODEL, train

st.set_page_config(page_title="Medical Chatbot")
st.title("Medical Chatbot")
st.caption("Diagnosis support and doctor recommendation. Not a substitute for emergency care.")

if not MODEL.exists():
    train()

bundle = joblib.load(MODEL)
model = bundle["model"]
lookup = {item["tag"]: item for item in bundle["intents"]}

if "history" not in st.session_state:
    st.session_state.history = [
        {"role": "bot", "text": lookup["greeting"]["response"]}
    ]
if "last_tag" not in st.session_state:
    st.session_state.last_tag = "greeting"

for turn in st.session_state.history:
    st.chat_message("assistant" if turn["role"] == "bot" else "user").write(turn["text"])

prompt = st.chat_input("Describe a symptom")
if prompt:
    st.session_state.history.append({"role": "user", "text": prompt})
    tag = model.predict([prompt])[0]
    # Keep prior specialist context if the new line looks like a follow-up.
    follow_ups = {"yes", "ok", "what next", "who should I see", "thanks"}
    if prompt.strip().lower() in follow_ups and st.session_state.last_tag != "greeting":
        tag = st.session_state.last_tag
    intent = lookup.get(tag, lookup["general"])
    reply = intent["response"]
    if intent.get("specialist"):
        reply += f" Recommended specialist: {intent['specialist']}."
    st.session_state.last_tag = tag
    st.session_state.history.append({"role": "bot", "text": reply})
    st.rerun()
