"""Guided medical intake chatbot with specialist routing."""

import joblib
import streamlit as st

from auth import is_signed_in, render_auth
from train import MODEL, train

st.set_page_config(page_title="Triage — Medical Chatbot", page_icon="✚", layout="wide")

CHIPS = [
    "chest pain",
    "itchy rash",
    "short of breath",
    "migraine",
    "stomach pain",
    "knee pain",
    "sore throat",
    "anxiety",
    "child fever",
    "red eye",
]


def bundle_load():
    if not MODEL.exists():
        train()
    return joblib.load(MODEL)


bundle = bundle_load()
model = bundle["model"]
lookup = {item["tag"]: item for item in bundle["intents"]}


def reply_for(text: str, last_tag: str) -> dict:
    follow_ups = {"yes", "ok", "what next", "who should i see", "thanks", "no", "a bit"}
    tag = model.predict([text])[0]
    if text.strip().lower() in follow_ups and last_tag not in {"greeting", ""}:
        tag = last_tag
    intent = lookup.get(tag, lookup["general"])
    return intent


if "history" not in st.session_state:
    greet = lookup["greeting"]
    st.session_state.history = [{"role": "bot", "text": greet["response"], "intent": greet}]
if "last_tag" not in st.session_state:
    st.session_state.last_tag = "greeting"
if "guest_turns" not in st.session_state:
    st.session_state.guest_turns = 0

user = render_auth("Triage")

st.markdown(
    """
    <style>
      .kicker { letter-spacing:.16em; text-transform:uppercase; color:#e8a06a; font-size:.78rem; }
      .card { background:#1b1814; border:1px solid rgba(243,234,216,.12); border-radius:16px; padding:1rem 1.1rem; }
      .emerg { border-color:#d4652f; }
    </style>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.25, 0.75], gap="large")
with left:
    st.markdown('<p class="kicker">Symptom routing · not a diagnosis</p>', unsafe_allow_html=True)
    st.title("Triage")
    st.caption("Describe a symptom or tap a chip. I suggest a specialist and a couple of follow-up questions.")

    for turn in st.session_state.history:
        with st.chat_message("assistant" if turn["role"] == "bot" else "user"):
            st.write(turn["text"])
            intent = turn.get("intent") or {}
            if turn["role"] == "bot" and intent.get("specialist"):
                urgency = intent.get("urgency", "medium")
                st.markdown(
                    f"**Suggested clinician:** {intent['specialist']}  \n"
                    f"**Urgency:** {urgency}"
                )
                follow = intent.get("followups") or []
                if follow:
                    st.write("Helpful follow-ups:")
                    for q in follow:
                        st.write(f"- {q}")

    chips = st.container()
    with chips:
        cols = st.columns(2)
        for i, chip in enumerate(CHIPS):
            if cols[i % 2].button(chip, key=f"chip-{chip}"):
                st.session_state.pending = chip

    typed = st.chat_input("Describe a symptom in your own words")
    incoming = typed or st.session_state.pop("pending", None)
    if incoming:
        guest_limit = 4
        user_turns = sum(1 for t in st.session_state.history if t["role"] == "user")
        if not is_signed_in() and user_turns >= guest_limit:
            st.warning("Guest mode allows 4 messages. Sign in (sidebar, demo / demo123) to keep chatting.")
        else:
            st.session_state.history.append({"role": "user", "text": incoming, "intent": None})
            intent = reply_for(incoming, st.session_state.last_tag)
            st.session_state.last_tag = intent["tag"]
            st.session_state.history.append({"role": "bot", "text": intent["response"], "intent": intent})
            st.rerun()

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("How this works")
    st.write(
        "A TF-IDF logistic model maps phrases to an intent, then we attach a specialist "
        "and urgency. It is inspired by symptom-checker flows (Ada, Buoy) but stays local and simple."
    )
    st.write("**Emergency signs:** sudden one-sided weakness, cannot breathe, crushing chest pain, suicidal thoughts.")
    if st.button("Reset conversation"):
        keep_user = st.session_state.get("user")
        st.session_state.clear()
        st.session_state.user = keep_user
        st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)
    last = st.session_state.last_tag
    if last in lookup and lookup[last].get("specialist"):
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Current recommendation")
        st.write(lookup[last]["specialist"])
        st.caption(lookup[last]["response"])
        st.markdown("</div>", unsafe_allow_html=True)
