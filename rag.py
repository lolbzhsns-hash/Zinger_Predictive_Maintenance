"""Task 4: bag-of-words retrieval over the Zinger maintenance knowledge-base chunks, regex entity extraction
and a grounded (extractive) answer. Nothing here predicts or re-assigns a fault class:
the fault class always comes from the trained model and is only used to lead retrieval."""
import re

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from common import DATA, FAULT_MODE, FAULTS, NUM, STAGE

chunks = pd.read_csv(DATA / "04_Maintenance_RAG_Chunks.csv")

# Bag-of-words: every chunk becomes a vector of word counts over the knowledge-base vocabulary.
# The token pattern splits sensor names such as vibration_rms_mm_s into words, so "vibration" matches them.
vectorizer = CountVectorizer(stop_words="english", token_pattern=r"[a-zA-Z]{2,}|\d+")
chunk_vectors = vectorizer.fit_transform(chunks["title"] + " " + chunks["keywords"] + " " + chunks["text"])

# ponytail: hand-set cut-off on a raw dot product (calibrated on the queries in scenarios.py).
# It only rejects questions with almost no knowledge-base vocabulary; an off-topic question that reuses its words
# still passes. Re-calibrate, or move to cosine/embeddings, if the corpus grows.
MIN_SCORE = 2


def guidance_query(label):
    """What the app retrieves for a prediction when the technician has not asked anything yet.
    The class is Normal or a station code (ZNG-0x); the station itself always tags the retrieval."""
    if label == "Normal":
        return "normal operation low risk continue monitoring planned maintenance profile"
    return f"{FAULT_MODE[label]} symptom triage response escalate inspect"


NUMBER = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"  # speech-to-text writes 1300 as "1,300"
# Sensor readings: spoken label + value (unit optional). They are inputs for the model, not question words.
LABELS = {
    "production_load_pct": r"(?:production\s+)?load",
    "motor_current_a": r"(?:motor\s+)?current",
    "vibration_rms_mm_s": r"(?<!fan )vibration",
    "motor_temp_c": r"motor\s+temp(?:erature)?",
    "conveyor_speed_m_min": r"(?:conveyor\s+)?(?<!drum )speed",
    "drum_speed_rpm": r"drum\s+speed",
    "pump_pressure_bar": r"(?:pump\s+)?pressure",
    "batter_temp_c": r"batter\s+temp(?:erature)?",
    "oil_temp_c": r"oil\s+temp(?:erature)?",
    "oil_flow_l_min": r"oil\s+flow",
    "heater_duty_pct": r"heater(?:\s+duty)?",
    "freezer_air_temp_c": r"freezer(?:\s+air)?\s+temp(?:erature)?",
    "fan_vibration_mm_s": r"fan\s+vibration",
    "packaging_rate_pcs_min": r"packaging(?:\s+rate)?",
}
assert list(LABELS) == NUM
READING_PATTERNS = {c: r"\b" + label + r"\D{0,15}" + NUMBER for c, label in LABELS.items()}
# Stations and failure modes as a technician says them -> the station code (also the fault class code).
ASSET_NAMES = {**{STAGE[a].lower(): a for a in FAULTS}, **{FAULT_MODE[a].lower(): a for a in FAULTS},
               "fryer": "ZNG-05", "freezer": "ZNG-06", "tumbler": "ZNG-02", "packaging line": "ZNG-07"}
ENTITY_PATTERNS = {
    "asset_id": r"\b(ZNG-0[1-7]|" + "|".join(sorted(map(re.escape, ASSET_NAMES), key=len, reverse=True)) + r")\b",
    "shift": r"\bshift\s+([AB])\b",
    **READING_PATTERNS,
}


def extract_entities(text):
    """Regex entities a technician may type or say, e.g. 'ZNG-05 oil flow 38 l/min, heater duty 70 percent'."""
    found = {}
    for name, pattern in ENTITY_PATTERNS.items():
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m and name in READING_PATTERNS:
            found[name] = float(m.group(1).replace(",", ""))
        elif m and name == "asset_id":
            found[name] = ASSET_NAMES.get(m.group(1).lower(), m.group(1).upper())
        elif m:
            found[name] = m.group(1).upper()
    return found


def strip_readings(text):
    """Remove the model inputs from a question so 'oil flow 38' does not pull retrieval towards the sensor-schema chunk."""
    for pattern in [ENTITY_PATTERNS["shift"], *READING_PATTERNS.values()]:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return text


def bow_scores(text):
    """Dot product between the text's word-count vector and every chunk's word-count vector."""
    return (chunk_vectors @ vectorizer.transform([text]).T).toarray().ravel()


def retrieve(query, fault=None, k=3, tag=None, sections=None):
    """Top-k chunks for the query. If the model predicted a fault (or the technician named a station), the station code
    is added to the query (prediction-led retrieval) so that station's chunks rank first when the
    question is generic. tag (one value or a list) restricts the search to chunks whose failure_code metadata
    (the knowledge base's ASSET_ID, GENERAL for ALL) is in it."""
    led = query + (f" {fault}" if fault in FAULTS else "")
    pool = chunks.assign(score=bow_scores(led))
    if tag:
        pool = pool[pool["failure_code"].isin([tag] if isinstance(tag, str) else tag)]
    if sections:
        pool = pool[pool["section"].isin(sections)]
    hits = pool.sort_values("score", ascending=False, kind="stable").head(k)
    return hits[hits["score"] > 0].to_dict("records")


def guidance(label, asset, k=2):
    """Evidence shown automatically for a prediction: the chunks of the station (its ASSET_ID tag), ranked by
    similarity to the guidance query of the predicted class (the station's normal-operation chunks for Normal)."""
    sections = ["ASSET_PROFILE", "PLANNED_MAINTENANCE"] if label == "Normal" else None
    return retrieve(guidance_query(label), k=k, tag=asset, sections=sections)


def answer(query, fault=None, k=3):
    """Grounded answer: quotes the best-matching knowledge-base chunk word for word, with its source.
    Returns {'status': ok | empty | insufficient, 'text': ..., 'evidence': [chunks with scores]}."""
    query = (query or "").strip()
    if not query:
        return {"status": "empty", "text": "I did not get a question. Please type or say a maintenance question.", "evidence": []}
    # A station named by the technician (code or name) leads retrieval and restricts it to that station + general chunks;
    # otherwise the model's prediction (fault = station code) leads.
    question = strip_readings(query)
    named = extract_entities(query).get("asset_id")
    evidence = retrieve(question, named or fault, k, tag=[named, "GENERAL"] if named else None)
    # The question must match the knowledge base on its own words; the prediction only helps with ranking.
    if bow_scores(question).max() < MIN_SCORE:
        return {
            "status": "insufficient",
            "text": "The knowledge-base evidence is insufficient to answer that. Please rephrase the question with "
                    "maintenance terms (for example the station, vibration, oil flow, pressure, escalation) "
                    "or consult an authorised supervisor.",
            "evidence": evidence,
        }
    top = evidence[0]
    return {"status": "ok", "text": f"{top['text']} (Source: {top['chunk_id']}, {top['section']}; {top['source']}.)", "evidence": evidence}
