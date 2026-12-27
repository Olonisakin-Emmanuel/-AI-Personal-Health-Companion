# -------------------------
# symptom_checker.py
# -------------------------
import streamlit as st
import joblib
import json
import pandas as pd
from collections import Counter
from difflib import get_close_matches
from fuzzywuzzy import process
from datetime import datetime
import os, uuid
from modules.ai_config import get_openai_client

ai_tip_cache = {}

# -------------------------------
# Load models & symptom columns
# -------------------------------
@st.cache_resource
def load_models_and_data():
    BASE_DIR = os.path.dirname(__file__)
    MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

    models_dict = {
        "Decision Tree": joblib.load(os.path.join(MODEL_DIR, "decision_tree_model.pkl")),
        "Random Forest": joblib.load(os.path.join(MODEL_DIR, "random_forest_model.pkl")),
        "Logistic Regression": joblib.load(os.path.join(MODEL_DIR, "logistic_regression_model.pkl")),
        "SVM": joblib.load(os.path.join(MODEL_DIR, "svm_model.pkl")),
        "Naive Bayes": joblib.load(os.path.join(MODEL_DIR, "naive_bayes_model.pkl"))
    }

    le_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

    with open(os.path.join(MODEL_DIR, "symptom_columns.json"), "r") as f:
        symptom_cols = [s.lower().strip() for s in json.load(f)]

    return models_dict, le_encoder, symptom_cols

# -------------------------------
# Symptom matching & prediction
# -------------------------------
def match_symptoms(symptoms, symptom_columns):
    matched = []
    for s in symptoms:
        s = s.lower().strip()
        closest = get_close_matches(s, symptom_columns, n=1, cutoff=0.7)
        if closest:
            matched.append(closest[0])
        else:
            fuzzy_match, score = process.extractOne(s, symptom_columns)
            if score >= 70:
                matched.append(fuzzy_match)
    return matched


def predict_disease(symptoms, models, le, symptom_columns):
    """
    Predict a condition using majority voting across
    successfully executed ML models.

    Agreement measures how many successful models
    selected the winning class. It is not clinical
    confidence or a probability of correctness.
    """

    matched = match_symptoms(symptoms, symptom_columns)


    matched = list(dict.fromkeys(matched))

    if not matched:
        return None, 0.0

    input_data = [
        1 if symptom in matched else 0
        for symptom in symptom_columns
    ]

    df = pd.DataFrame([input_data], columns=symptom_columns)

    predictions = []

    for model_name, model in models.items():
        try:
            encoded_prediction = model.predict(df)[0]
            prediction = le.inverse_transform(
                [encoded_prediction]
            )[0]

            predictions.append(str(prediction))

        except Exception as e:
            with open("error_logs.txt", "a", encoding="utf-8") as f:
                f.write(
                    f"{datetime.now()} | "
                    f"{model_name}: {str(e)}\n"
                )

    if not predictions:
        return None, 0.0

    votes = Counter(predictions)

    disease, winning_votes = votes.most_common(1)[0]


    agreement = (
        winning_votes / len(predictions)
    ) * 100

    return disease, round(agreement, 2)



def get_ai_tip(disease, language):
    key = f"{disease}_{language}"

    # Return cached tip if available
    if key in ai_tip_cache:
        return ai_tip_cache[key]

    # Get shared OpenAI client
    client = get_openai_client()

    if client is None:
        return "💡 Tip unavailable right now."

    prompt = f"""
    You are an educational AI health assistant.

    Provide one very short, safe and practical health
    education tip about {disease}.

    Respond in {language}.

    Do not diagnose, prescribe medication or recommend
    changing prescribed treatment.
    Encourage professional medical advice where appropriate.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": prompt}
            ],
            max_tokens=100,
            temperature=0.4
        )

        tip = response.choices[0].message.content.strip()

        if tip:
            ai_tip_cache[key] = tip
            return tip

        return "💡 Tip unavailable right now."

    except Exception as e:
        with open("error_logs.txt", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now()}: {str(e)}\n")

        return "💡 Tip unavailable right now."


# -------------------------------
# Follow-up questions
# -------------------------------
followup_map = {
    "fever": [
        {"question": "Do you have cough or chest pain?", "symptom_key": "cough"},
        {"question": "Are you feeling chills or sweating?", "symptom_key": "chills"},
        {"question": "Do you have headache?", "symptom_key": "headache"}
    ],
    "cough": [
        {"question": "Is it a dry cough?", "symptom_key": "dry cough"},
        {"question": "Do you have difficulty breathing?", "symptom_key": "shortness of breath"},
        {"question": "Do you have chest pain?", "symptom_key": "chest pain"}
    ],
    "headache": [
        {"question": "Do you feel dizzy?", "symptom_key": "dizziness"},
        {"question": "Do you have blurred vision?", "symptom_key": "blurred vision"},
        {"question": "Do you have nausea or vomiting?", "symptom_key": "nausea"}
    ],
}

# -------------------------------
# Main function
# -------------------------------
def run_symptom_checker():
    st.title("🤖 Symptom Checker")

    # --- Initialize session_state safely ---
    
    for key in ["page", "followup_index", "selected_main_symptom", "answers", "followup_queue", "session_id"]:
        if key not in st.session_state:
            st.session_state[key] = "main" if key == "page" else 0 if key == "followup_index" else None if key in ["selected_main_symptom", "session_id"] else {}
    
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    models, le, symptom_columns = load_models_and_data()

    language = st.selectbox(
        "Select Language / Zaɓi Yare / Yan aṣayan rẹ / Họrọ Asụsụ gị:",
        ["English", "Yoruba", "Hausa", "Igbo"]
    )

    translations = {
        "English": {"select_symptoms": "Select your symptoms:", "predict": "🔍 Predict Disease"},
        "Yoruba": {"select_symptoms": "Yan awọn aami aisan rẹ:", "predict": "🔍 Ṣe ayẹwo Arun"},
        "Hausa": {"select_symptoms": "Zaɓi alamomin cutar ku:", "predict": "🔍 Yi Hasashen Cuta"},
        "Igbo": {"select_symptoms": "Họrọ mgbaàmà gị:", "predict": "🔍 Mee Amụma Ọrịa"},
    }

    st.subheader(translations[language]["select_symptoms"])
    selected_symptoms = st.multiselect("Select symptoms", options=symptom_columns)
    manual_input = st.text_input("Or type additional symptoms (comma-separated):", placeholder="fever, cough")

    user_symptoms = list(set(
        [s.lower().strip() for s in selected_symptoms] +
        [s.lower().strip() for s in manual_input.split(",") if s.strip()]
    ))

    # --- Trigger follow-up ---
    if len(user_symptoms) > 0 and st.button(translations[language]["predict"]):
        st.session_state.selected_main_symptom = user_symptoms[0]
        st.session_state.followup_index = 0
        st.session_state.answers = {}
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.followup_queue = None
        st.session_state.page = "followup"
        st.rerun()

    # --- Follow-up logic ---
    if st.session_state.page == "followup":
        if st.session_state.followup_queue is None:
            st.session_state.followup_queue = [s for s in user_symptoms if s in followup_map]

        if st.session_state.followup_queue:
            main_symptom = st.session_state.followup_queue[0]
            questions = followup_map[main_symptom]
            index = st.session_state.followup_index
            total_q = len(questions)

            st.markdown(f"### 🧠 Follow-up for: **{main_symptom.capitalize()}**")
            st.progress(index / total_q)

            if index < total_q:
                q = questions[index]
                with st.expander(f"Question {index+1} of {total_q}"):
                    answer = st.radio(q['question'], ["Yes","No"], key=f"{main_symptom}_{index}")
                    if st.button("Next ➡️", key=f"next_{main_symptom}_{index}"):
                        st.session_state.answers[q["symptom_key"]] = (answer=="Yes")
                        st.session_state.followup_index += 1
                        st.rerun()
            else:
                st.session_state.followup_queue.pop(0)
                st.session_state.followup_index = 0
                st.rerun()
        else:
            run_prediction(user_symptoms, models, le, symptom_columns, language)

# -------------------------------
# Prediction runner
# -------------------------------
def run_prediction(user_symptoms, models, le, symptom_columns, language):
    prediction_symptoms = list(user_symptoms)

    # Add symptoms from follow-up answers
    for key, value in st.session_state.answers.items():
        if value and key not in prediction_symptoms:
            prediction_symptoms.append(key)

    # Generate ML prediction
    disease, agreement = predict_disease(
        prediction_symptoms, models, le, symptom_columns
    )

    ai_tip = ""

    st.markdown("### 🧠 Prediction Results")

    if disease is not None:
        st.success(f"Predicted condition: {disease}")

        st.metric("Model Agreement", f"{agreement:.1f}%")

        st.caption(
            "Model agreement indicates how many successfully executed "
            "models selected the same result. It is not a medical "
            "confidence score or diagnosis."
        )

        # Get optional AI health tip
        ai_tip = get_ai_tip(disease, language)

        if ai_tip and "unavailable" not in ai_tip.lower():
            st.info(f"💡 AI Health Tip: {ai_tip}")
        else:
            st.info(
                "AI health tips are temporarily unavailable. "
                "The ML prediction is still available."
            )

    else:
        st.warning(
            "The machine learning models could not generate a "
            "prediction from the supplied symptoms."
        )

    st.caption(
        "Educational demonstration only. This result is not a medical "
        "diagnosis or a substitute for professional care."
    )

    
    # Store prediction in the current user's session only
    if st.session_state.session_id is None:
        st.session_state.session_id = str(uuid.uuid4())

    result = {
        "session_id": st.session_state.session_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "symptoms": ", ".join(prediction_symptoms),
        "followup_answers": json.dumps(st.session_state.answers),
        "predicted_disease": disease or "No prediction",
        "confidence": agreement,
        "risk": "Not assessed",
        "ai_tip": ai_tip,
    }

    # Prevent the same prediction from being saved twice
    if not any(
        item.get("session_id") == st.session_state.session_id
        for item in st.session_state.prediction_history
    ):
        st.session_state.prediction_history.append(result)

    # Celebration animation
    st.balloons()

    # Start a new prediction
    if st.button("🔁 Start New Prediction"):
        for key in [
            "followup_index",
            "selected_main_symptom",
            "answers",
            "followup_queue",
            "session_id"
        ]:
            st.session_state[key] = (
                None if key in ["selected_main_symptom", "session_id"]
                else 0 if key == "followup_index"
                else {}
            )

        st.session_state.page = "main"
        st.rerun()
