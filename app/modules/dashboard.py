
# -------------------------
# dashboard.py
# -------------------------

import streamlit as st
import pandas as pd
import plotly.express as px
import json


def show_dashboard():

    st.title("📊 Predictions Dashboard")
    st.caption(
        "Overview of your recorded symptom prediction sessions."
    )

    # -------------------------
    # Get current user's prediction history
    # -------------------------
    prediction_history = st.session_state.get(
        "prediction_history", []
    )

    if not prediction_history:
        st.warning(
            "No predictions found yet. "
            "Run the Symptom Checker first!"
        )
        return

    # Convert current session history to DataFrame
    df_logs = pd.DataFrame(prediction_history)

    # -------------------------
    # Prepare data
    # -------------------------
    required_columns = [
        "timestamp",
        "symptoms",
        "followup_answers",
        "predicted_disease",
        "confidence",
        "ai_tip"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df_logs.columns
    ]

    if missing_columns:
        st.error(
            "Dashboard data is missing required columns: "
            f"{', '.join(missing_columns)}"
        )
        return

    df_logs["confidence"] = pd.to_numeric(
        df_logs["confidence"], errors="coerce"
    ).fillna(0)

    df_logs["timestamp"] = pd.to_datetime(
        df_logs["timestamp"], errors="coerce"
    )

    df_logs = (
        df_logs.sort_values(
            by="timestamp",
            ascending=False,
            na_position="last"
        )
        .reset_index(drop=True)
    )

    # -------------------------
    # Dashboard overview
    # -------------------------
    total_predictions = len(df_logs)

    unique_conditions = df_logs[
        "predicted_disease"
    ].replace(
        ["No prediction", "AI Suggested", ""], pd.NA
    ).dropna().nunique()

    average_agreement = df_logs["confidence"].mean()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Predictions", total_predictions)
    col2.metric("Unique Predicted Conditions", unique_conditions)
    col3.metric(
        "Average Model Agreement",
        f"{average_agreement:.1f}%"
    )

    st.markdown("---")

    # -------------------------
    # Show last 5 predictions
    # -------------------------
    last5 = df_logs.head(5).copy()

    last5["session_label"] = [
        f"Prediction {i + 1}"
        for i in range(len(last5))
    ]

    selected_session = st.selectbox(
        "Select a prediction to view:",
        last5["session_label"]
    )

    session_data = last5[
        last5["session_label"] == selected_session
    ].iloc[0]

    # -------------------------
    # Prediction details
    # -------------------------
    st.markdown("### 🩺 Prediction Details")

    col1, col2 = st.columns(2)

    with col1:
        st.write(
            f"**Timestamp:** {session_data['timestamp']}"
        )
        st.write(
            f"**Symptoms:** {session_data['symptoms']}"
        )
        st.write(
            f"**Follow-up Answers:** "
            f"{session_data['followup_answers']}"
        )

    with col2:
        st.write(
            f"**Predicted Condition:** "
            f"{session_data['predicted_disease']}"
        )

        st.metric(
            "Model Agreement",
            f"{session_data['confidence']:.1f}%"
        )

        st.caption(
            "Agreement among successfully executed ML models; "
            "not a medical confidence score."
        )

        ai_tip = session_data.get("ai_tip")

        if pd.notna(ai_tip) and ai_tip:
            st.info(f"💡 Health Tip: {ai_tip}")

    # -------------------------
    # Model Agreement Chart
    # -------------------------
    st.markdown("### 📈 Model Agreement")

    df_graph = pd.DataFrame({
        "Metric": ["Model Agreement"],
        "Value": [float(session_data["confidence"])]
    })

    fig = px.bar(
        df_graph,
        x="Metric",
        y="Value",
        text="Value",
        title="Agreement Among ML Models",
        range_y=[0, 100],
        height=350
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    st.plotly_chart(fig, use_container_width=True)

    # -------------------------
    # Quick Summary
    # -------------------------
    st.markdown("---")
    st.markdown("### 📋 Quick Summary")

    symptoms = str(session_data["symptoms"])

    symptom_count = len([
        symptom for symptom in symptoms.split(",")
        if symptom.strip()
    ])

    try:
        followup_data = json.loads(
            session_data["followup_answers"]
        )
        followup_count = len(followup_data)
    except (json.JSONDecodeError, TypeError):
        followup_count = 0

    summary_col1, summary_col2, summary_col3 = st.columns(3)

    summary_col1.metric(
        "Symptoms Recorded", symptom_count
    )

    summary_col2.metric(
        "Follow-up Questions", followup_count
    )

    summary_col3.metric(
        "Predicted Condition",
        str(session_data["predicted_disease"])
    )

    # -------------------------
    # Analytics: Top Predicted Conditions
    # -------------------------
    st.markdown("---")
    st.markdown("### 📊 Top Predicted Conditions")

    valid_predictions = df_logs[
        ~df_logs["predicted_disease"].isin(
            ["No prediction", "AI Suggested", ""]
        )
    ]

    top_conditions = (
        valid_predictions["predicted_disease"]
        .value_counts()
        .head(5)
    )

    if not top_conditions.empty:
        st.bar_chart(top_conditions)
    else:
        st.info(
            "No valid prediction records available for analytics."
        )

    st.caption(
        "This dashboard presents historical model outputs "
        "for educational demonstration purposes only."
    )
