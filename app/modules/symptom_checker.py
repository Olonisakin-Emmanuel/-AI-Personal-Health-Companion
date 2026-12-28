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
followup_translations = {
    "English": {
        "fever": [
            "Do you have cough or chest pain?",
            "Are you feeling chills or sweating?",
            "Do you have headache?"
        ],
        "cough": [
            "Is it a dry cough?",
            "Do you have difficulty breathing?",
            "Do you have chest pain?"
        ],
        "headache": [
            "Do you feel dizzy?",
            "Do you have blurred vision?",
            "Do you have nausea or vomiting?"
        ]
    },

    "Yoruba": {
        "fever": [
            "Ṣe o n kọ́ tàbí ṣe àyà rẹ ń dun ọ?",
            "Ṣe òtútù ń mú ọ tàbí o ń rẹ́rìn-ín?",
            "Ṣe orí ń ṣe ọ?"
        ],
        "cough": [
            "Ṣé ikọ́ gbígbẹ ni o ní?",
            "Ṣé o ní ìṣòro mímí?",
            "Ṣé àyà rẹ ń dun ọ?"
        ],
        "headache": [
            "Ṣé orí ń yí ọ?",
            "Ṣé ojú rẹ ń rí ohun ríran?",
            "Ṣé inú ń bí ọ tàbí o ń bì?"
        ]
    },

    "Hausa": {
        "fever": [
            "Kana tari ko kana jin ciwon ƙirji?",
            "Kana jin sanyi ko zufa?",
            "Kana jin ciwon kai?"
        ],
        "cough": [
            "Busasshen tari kake yi?",
            "Kana samun wahalar numfashi?",
            "Kana jin ciwon ƙirji?"
        ],
        "headache": [
            "Kana jin jiri?",
            "Kana ganin abubuwa ba da kyau?",
            "Kana jin tashin zuciya ko amai?"
        ]
    },

    "Igbo": {
        "fever": [
            "Ị na-akwara ụkwara ka ọ bụ obi gị na-afụ gị?",
            "Ahụ̀ na-ajụ gị oyi ka ọ bụ ị na-agba ọsụsọ?",
            "Isi na-afụ gị?"
        ],
        "cough": [
            "Ụkwara kpọrọ nkụ ka ị na-akwara?",
            "Ị na-enwe nsogbu iku ume?",
            "Obi gị na-afụ gị?"
        ],
        "headache": [
            "Isi na-agbagharị gị?",
            "Ị na-ahụ ihe nke ọma?",
            "Ị na-enwe ọgbụgbọ ma ọ bụ ịgbọ agbọ?"
        ]
    }
}


# -------------------------------
# Main function
# -------------------------------
def run_symptom_checker():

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
        "English": {
            "title": "Symptom Checker",
            "symptom_label": "Select symptoms",
            "manual_input": "Or type additional symptoms (comma-separated):",
            "predict": "🔍 Predict Disease",
            "followup": "Follow-up for",
            "question": "Question",
            "yes": "Yes",
            "no": "No",
            "next": "Next ➡️",
            "results": "🧠 Prediction Results",
            "predicted": "Predicted condition:",
            "agreement": "Model Agreement",
            "agreement_explanation": (
                "Model agreement indicates how many successfully "
                "executed models selected the same result. It is not "
                "a medical confidence score or diagnosis."
            ),
            "ai_tip": "💡 AI Health Tip:",
            "tip_unavailable": "AI health tips are temporarily unavailable.",
            "no_prediction": (
                "The machine learning models could not generate "
                "a prediction from the supplied symptoms."
            ),
            "disclaimer": (
                "Educational demonstration only. This result is not "
                "a medical diagnosis or a substitute for professional care."
            ),
            "new_prediction": "🔁 Start New Prediction"
        },
    
        "Yoruba": {
            "title": "Olùṣàyẹ̀yẹ Àwọn Àmì Àìsàn",
            "symptom_label": "Yan àwọn àmì àìsàn",
            "manual_input": "Tàbí kọ àwọn àmì àìsàn míì síbí:",
            "select_symptoms": "Yan àwọn àmì àìsàn rẹ:",
            "predict": "🔍 Ṣe asọtẹlẹ arun",
            "followup": "Awọn ibeere afikun nipa",
            "question": "Ibeere",
            "yes": "Bẹẹni",
            "no": "Rara",
            "next": "Tẹsiwaju ➡️",
            "results": "🧠 Awọn abajade asọtẹlẹ",
            "predicted": "Arun ti a sọtẹlẹ:",
            "agreement": "Ibaramu awọn awoṣe",
            "agreement_explanation": (
                "Ibaramu awọn awoṣe fihan iye awọn awoṣe ti o ṣiṣẹ "
                "ti o yan abajade kanna. Eyi kii ṣe idaniloju iṣoogun "
                "tabi ayẹwo aisan."
            ),
            "ai_tip": "💡 Imọran ilera AI:",
            "tip_unavailable": "Awọn imọran ilera AI ko si lọwọlọwọ.",
            "no_prediction": (
                "Awọn awoṣe ẹkọ ẹrọ ko le ṣe asọtẹlẹ "
                "lati awọn aami aisan ti a pese."
            ),
            "disclaimer": (
                "Eyi jẹ fun ẹkọ ati ifihan nikan. Abajade yii kii ṣe "
                "ayẹwo iṣoogun tabi aropo fun itọju alamọdaju."
            ),
            "new_prediction": "🔁 Bẹrẹ asọtẹlẹ tuntun"
        },
    
        "Hausa": {
            "title": "Mai duba alamomin cuta",
            "symptom_label": "Zaɓi alamomin cuta",
            "manual_input": "Ko rubuta wasu alamomi (raba su da waƙafi):",
            "predict": "🔍 Yi hasashen cuta",
            "followup": "Ƙarin tambayoyi game da",
            "question": "Tambaya",
            "yes": "Eh",
            "no": "A'a",
            "next": "Na gaba ➡️",
            "results": "🧠 Sakamakon hasashe",
            "predicted": "Cutar da aka yi hasashe:",
            "agreement": "Daidaiton samfuran",
            "agreement_explanation": (
                "Daidaiton samfura yana nuna yawan samfuran da suka "
                "yi aiki kuma suka zaɓi sakamako iri ɗaya. "
                "Wannan ba tabbataccen ganewar likita ba ne."
            ),
            "ai_tip": "💡 Shawarar lafiya ta AI:",
            "tip_unavailable": "Ba a samun shawarwarin lafiya na AI a yanzu.",
            "no_prediction": (
                "Samfuran koyon na'ura ba su iya yin hasashe "
                "daga alamomin da aka bayar ba."
            ),
            "disclaimer": (
                "Wannan don ilimi da gwaji ne kawai. "
                "Sakamakon ba ganewar likita ba ne kuma "
                "ba ya maye gurbin kulawar ƙwararren likita."
            ),
            "new_prediction": "🔁 Fara sabon hasashe"
        },
    
        "Igbo": {
            "title": "Onye Nyocha Ihe Ịrịba Ama Ọrịa",
            "symptom_label": "Họrọ ihe ịrịba ama ọrịa",
            "manual_input": "Ma ọ bụ dee ihe ịrịba ama ndị ọzọ (kewaa ha na rikoma):",
            "predict": "🔍 Mee amụma ọrịa",
            "followup": "Ajụjụ ndị ọzọ gbasara",
            "question": "Ajụjụ",
            "yes": "Ee",
            "no": "Mba",
            "next": "Gaa n'ihu ➡️",
            "results": "🧠 Nsonaazụ amụma",
            "predicted": "Ọrịa e buru amụma:",
            "agreement": "Nkwekọrịta nke ụdị igwe",
            "agreement_explanation": (
                "Nkwekọrịta a na-egosi ọnụọgụ ụdị igwe ndị rụrụ ọrụ "
                "ma họrọ otu nsonaazụ. Nke a abụghị nyocha ahụike "
                "ma ọ bụ nkwenye na ọrịa dị."
            ),
            "ai_tip": "💡 Ndụmọdụ ahụike AI:",
            "tip_unavailable": "Ndụmọdụ ahụike AI adịghị ugbu a.",
            "no_prediction": (
                "Ụdị igwe mmụta enweghị ike ịkọ amụma "
                "site na mgbaàmà e nyere."
            ),
            "disclaimer": (
                "Nke a bụ naanị maka mmụta na ngosi. "
                "Nsonaazụ a abụghị nyocha ahụike ma ọ bụ "
                "nnọchi anya nlekọta dọkịta."
            ),
            "new_prediction": "🔁 Malite amụma ọhụrụ"
        }
    }

    st.title(f"🤖 {translations[language]['title']}")
    
    st.subheader(translations[language]["symptom_label"])
    selected_symptoms =st.multiselect(
        translations[language]["symptom_label"],
        options=symptom_columns
    )
    manual_input = st.text_input(
        translations[language]["manual_input"],
        placeholder="fever, cough"
    )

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

            st.markdown(
                f"### 🧠 {translations[language]['followup']} "
                f"**{main_symptom.capitalize()}**"
            )
            st.progress(index / total_q)

            if index < total_q:
                q = questions[index]
                with st.expander(
                    f"{translations[language]['question']} {index+1} of {total_q}"
                ):
                    question_text = followup_translations[language][main_symptom][index]
                
                    answer = st.radio(
                        question_text,
                        [translations[language]["yes"], translations[language]["no"]],
                        key=f"{main_symptom}_{index}"
                    )
                
                    if st.button(
                        translations[language]["next"],
                        key=f"next_{main_symptom}_{index}"
                    ):
                        st.session_state.answers[q["symptom_key"]] = (
                            answer == translations[language]["yes"]
                        )
                        st.session_state.followup_index += 1
                        st.rerun()
            else:
                st.session_state.followup_queue.pop(0)
                st.session_state.followup_index = 0
                st.rerun()
        else:
            run_prediction(user_symptoms, models, le, symptom_columns, language, translations)

# -------------------------------
# Prediction runner
# -------------------------------
def run_prediction(user_symptoms, models, le, symptom_columns, language, translations):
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
    
    st.markdown(f"### {translations[language]['results']}")
    
    if disease is not None:
        st.success(
            f"{translations[language]['predicted']} {disease}"
        )
    
        st.metric(
            translations[language]["agreement"],
            f"{agreement:.1f}%"
        )
    
        st.caption(
            translations[language]["agreement_explanation"]
        )
    
        ai_tip = get_ai_tip(disease, language)
    
        if ai_tip and "unavailable" not in ai_tip.lower():
            st.info(
                f"{translations[language]['ai_tip']} {ai_tip}"
            )
        else:
            st.info(translations[language]["tip_unavailable"])
    
    else:
        st.warning(translations[language]["no_prediction"])
    
    st.caption(translations[language]["disclaimer"])

    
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
    if st.button(translations[language]["new_prediction"]):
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
