"""Task 5: the integrated maintenance assistant.   Run:  streamlit run app.py

reading (sidebar / preset / spoken values) -> trained model -> predicted class + confidence
                                           -> prediction-led knowledge-base retrieval -> grounded answer (text + speech)
Every prediction and question is appended to logs/interactions.csv.
"""
import csv
import io
import json
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st

import rag
from common import ART, ASSETS, CAT, DISCLAIMER, FAULT_MODE, NUM, ROOT, STAGE, predict

LOG = ROOT / "logs" / "interactions.csv"
MANUAL = "Manual input"

st.set_page_config(page_title="Zinger Predictive Maintenance Assistant", layout="wide")
state = st.session_state


@st.cache_resource
def load():
    return (joblib.load(ART / "model.joblib"), json.loads((ART / "metrics.json").read_text())["model_version"],
            {s["name"]: s for s in json.loads((ART / "scenarios.json").read_text())})


model, version, presets = load()
META = json.loads((ART / "meta.json").read_text())
# Plausible range per sensor = training min/max with a margin. Anything outside is rejected, not clipped.
RANGES = {c: tuple(META["range"][c]) for c in NUM}
SHIFTS = ["A", "B"]


def station_defaults(asset):
    """Median of each sensor the station really has (training data); the sidebar only shows those sensors."""
    state.update(META["median"][asset])


def log_event(**fields):
    """Audit trail (SOP section 14): one CSV row per prediction or question."""
    LOG.parent.mkdir(exist_ok=True)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "model_version": version, **fields}
    columns = ["timestamp", "event", "data_source", "machine_id", *CAT, *NUM, "model_version", "predicted_class",
               "confidence", "question", "entities", "status", "retrieved", "response"]
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)


def transcribe(wav_bytes):
    """Speech-to-text with the free Google Web Speech API (needs internet; the typed box is the fallback)."""
    import speech_recognition as sr
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
        return recognizer.recognize_google(recognizer.record(source))


def speak(text):
    """Text-to-speech as MP3 bytes, or None when offline (the text answer is always shown)."""
    try:
        from gtts import gTTS
        buffer = io.BytesIO()
        gTTS(text).write_to_fp(buffer)
        return buffer.getvalue()
    except Exception:
        return None


# ── Callbacks run before the page is redrawn, so they may change the sidebar inputs ──
def load_preset():
    case = presets.get(state.preset)
    if case:
        station_defaults(case["machine_id"])
        state.update({k: v for k, v in case["reading"].items() if v is not None})
        state.machine_id = state.asset_id = case["machine_id"]


def change_station():
    """A different station has different sensors: start from its typical values."""
    station_defaults(state.asset_id)
    state.machine_id, state.preset = state.asset_id, MANUAL


def ask(question):
    """Queue a question; readings found in it by regex (e.g. '1300 rpm') update the sidebar inputs."""
    entities = rag.extract_entities(question)
    if "asset_id" in entities and entities["asset_id"] != state.asset_id:  # a named station switches the sidebar first
        state.asset_id = entities["asset_id"]
        change_station()
    for name, value in entities.items():
        if name in NUM:
            low, high = RANGES[name]
            if name not in META["sensors"][state.asset_id]:
                state.notice = f"{state.asset_id} has no {name} sensor; the value {value:g} was ignored."
            elif low <= value <= high:
                state[name], state.preset = value, MANUAL
            else:  # implausible readings are flagged for review, never silently replaced (SOP section 2)
                state.notice = f"Ignored implausible reading: {name} = {value:g} (accepted range {low:g} to {high:g})."
        elif name == "shift":
            state["shift"], state.preset = value, MANUAL
    state.pending = question


def on_typed():
    ask(state.typed)


def on_voice():
    if state.voice is None:
        return
    try:
        ask(transcribe(state.voice.getvalue()))
    except Exception as error:  # nothing understood, or no internet
        state.notice = f"Could not transcribe the recording ({type(error).__name__}). Please use the typed box."


# ── Sidebar: machine reading ──
if "preset" not in state:
    state.preset = next(iter(presets))
    load_preset()
with st.sidebar:
    st.header("Machine reading")
    st.selectbox("Scenario", [*presets, MANUAL], key="preset", on_change=load_preset,
                 help="Preset cases are rows of the Zinger test split (synthetic), not factory observations.")
    st.selectbox("Station", list(ASSETS.index), key="asset_id", on_change=change_station,
                 format_func=lambda a: f"{a} · {STAGE[a]}")
    st.text_input("Machine ID", key="machine_id")
    st.selectbox("Shift", SHIFTS, key="shift")
    st.caption(f"Sensors fitted at {state.asset_id} (synthetic channels, not verified on site):")
    for name in META["sensors"][state.asset_id]:
        low, high = RANGES[name]
        st.number_input(name, low, high, step=(high - low) / 200, key=name, format="%.2f")
    speak_answers = st.toggle("Speak answers", value=True)
    st.caption("Input ranges cover the training data. Values outside them are outside what the model has seen.")

reading = {c: state[c] for c in CAT + NUM if c in CAT or c in META["sensors"][state.asset_id]}  # other channels stay empty
case = presets.get(state.preset)
if case and {k: v for k, v in reading.items()} == {k: v for k, v in case["reading"].items() if v is not None}:
    source = f"Zinger synthetic line, test-split row {case['row']} (recorded label: {case['true_label']})"
else:
    source = "Manual / simulated input (not a factory measurement)"

# ── Prediction ──
label, confidence, probabilities = predict(model, reading)
guidance = rag.guidance(label, state.asset_id)
if state.get("last_logged") != (reading, state.machine_id):
    state.last_logged = (reading, state.machine_id)
    log_event(event="prediction", data_source=source, machine_id=state.machine_id, **reading, predicted_class=label,
              confidence=round(confidence, 3), retrieved="; ".join(f"{e['chunk_id']} ({e['score']:.0f})" for e in guidance))

st.title("Zinger Predictive Maintenance Assistant")
st.warning(DISCLAIMER, icon="⚠️")


def show_evidence(evidence):
    for i, e in enumerate(evidence):
        with st.expander(f"{e['chunk_id']} · {e['section']} · {e['title']} · similarity {e['score']:.0f}", expanded=i == 0):
            st.write(e["text"])
            st.caption(f"Source: {e['source']} · station tag: {e['failure_code']}")


left, right = st.columns(2)
with left:
    st.subheader("Model prediction")
    a, b = st.columns(2)
    a.metric("Predicted class", label if label == "Normal" else f"{label} · {FAULT_MODE[label]}")
    b.metric("Confidence", f"{confidence:.0%}")
    st.dataframe(pd.DataFrame({"class": probabilities.keys(), "probability": probabilities.values()})
                 .sort_values("probability", ascending=False), hide_index=True,
                 column_config={"probability": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
    st.caption(f"Data source: {source}")
    st.caption(f"Model: {version}")
with right:
    st.subheader(f"Knowledge-base guidance for {state.asset_id} (predicted class: {label})")
    st.caption("Retrieved by bag-of-words dot-product similarity, led by the model's prediction. "
               "Class = Normal, or the station's code when a breakdown is expected within 24 h.")
    show_evidence(guidance)

# ── Assistant: voice or typed question ──
st.subheader("Ask the maintenance assistant")
st.caption('Examples: "Oil flow is lower than the historical baseline on the fryer, what do I check?" or say readings such as '
           '"ZNG-05 oil flow 38, heater duty 70" to update the inputs.')
st.audio_input("Ask by voice", key="voice", on_change=on_voice)
if state.get("notice"):
    st.error(state.pop("notice"))

new_answer = state.get("pending") is not None
if new_answer:
    question = state.pop("pending")
    reply = rag.answer(question, label if label != "Normal" else None)
    entities = rag.extract_entities(question)
    if reply["status"] == "insufficient" and any(name in NUM for name in entities):
        # Only readings were given (no question): report the new prediction with its SOP guidance.
        reply = {"status": "prediction", "evidence": guidance,
                 "text": f"Readings updated. The model predicts {label} with {confidence:.0%} confidence. "
                         f"{guidance[0]['text']} (Source: {guidance[0]['chunk_id']}, {guidance[0]['section']}.)"}
    state.setdefault("chat", []).append({"question": question, "reply": reply, "entities": entities, "label": label})
    log_event(event="question", data_source=source, machine_id=state.machine_id, **reading, predicted_class=label,
              confidence=round(confidence, 3), question=question, entities=json.dumps(entities), status=reply["status"],
              retrieved="; ".join(f"{e['chunk_id']} ({e['score']:.0f})" for e in reply["evidence"]), response=reply["text"])

speech_slot = None
for i, turn in enumerate(state.get("chat", [])):
    with st.chat_message("user"):
        st.write(turn["question"] or "(empty question)")
        if turn["entities"]:
            st.caption(f"Entities found by regex: {turn['entities']}")
    with st.chat_message("assistant"):
        st.write(turn["reply"]["text"])
        st.caption(f"Model prediction when asked: {turn['label']} · answer status: {turn['reply']['status']}")
        if turn["reply"]["status"] in ("ok", "prediction"):
            show_evidence(turn["reply"]["evidence"])
        if new_answer and speak_answers and i == len(state.chat) - 1:
            speech_slot = st.empty()
st.chat_input("Type a maintenance question", key="typed", on_submit=on_typed)
with st.expander("Interaction log (logs/interactions.csv)"):
    if LOG.exists():
        st.dataframe(pd.read_csv(LOG).tail(20), hide_index=True)

if speech_slot:  # the text answer is already on screen; speech follows when it is ready
    audio = speak(state.chat[-1]["reply"]["text"])
    if audio:
        speech_slot.audio(audio, format="audio/mp3", autoplay=True)
    else:
        speech_slot.caption("Voice output is unavailable (no internet). The text answer above is complete.")
