
# -------------------------
# report_analyzer.py
# -------------------------

import streamlit as st
from modules.ai_config import get_openai_client


def analyze_medical_report():
    st.title("📄 Medical Report Analyzer")

    st.write(
        "Upload your medical report (PDF or TXT) "
        "to receive an educational summary of its contents."
    )

    st.warning(
        "This feature provides educational information only. "
        "It does not diagnose medical conditions or replace "
        "professional medical interpretation."
    )

    uploaded_file = st.file_uploader(
        "Upload medical report",
        type=["pdf", "txt"]
    )

    if uploaded_file is not None:

        content = ""

        # -------------------------
        # Extract PDF text
        # -------------------------
        if uploaded_file.type == "application/pdf":
            try:
                from PyPDF2 import PdfReader

                reader = PdfReader(uploaded_file)

                for page in reader.pages:
                    page_text = page.extract_text() or ""
                    content += page_text + "\n"

            except Exception:
                st.error(
                    "Unable to read this PDF. "
                    "Please check the file and try again."
                )
                return

        # -------------------------
        # Extract TXT content
        # -------------------------
        elif uploaded_file.type == "text/plain":
            try:
                content = uploaded_file.read().decode("utf-8")
            except UnicodeDecodeError:
                st.error(
                    "Unable to read this text file. "
                    "Please upload a UTF-8 encoded TXT file."
                )
                return

        # -------------------------
        # Validate extracted content
        # -------------------------
        content = content.strip()

        if not content:
            st.warning(
                "No readable text was found in this report. "
                "If it is a scanned PDF, text extraction may "
                "not be supported."
            )
            return

        if len(content) > 30000:
            st.warning(
                "This report is too large for processing. "
                "Please upload a shorter report."
            )
            return

        st.success("Report successfully loaded.")

        # -------------------------
        # Initialize OpenAI
        # -------------------------
        client = get_openai_client()

        if client is None:
            st.warning(
                "AI report analysis is temporarily unavailable "
                "because the AI service is not configured."
            )

            st.markdown(
                "**Project Developer:** Emmanuel Olonisakin"
            )
            st.markdown(
                "**Contact:** "
                "[olonisakinemmanuel5@gmail.com]"
                "(mailto:olonisakinemmanuel5@gmail.com)"
            )
            return

        # -------------------------
        # Generate report insights
        # -------------------------
        try:
            prompt = f"""
You are an AI assistant providing educational explanations
of medical report contents.

Analyse the report below and provide:

1. A concise summary.
2. Important findings and values mentioned.
3. Simple explanations of medical terms.
4. Any values explicitly marked high or low in the report.

Important:
- Do not diagnose the patient.
- Do not invent missing results or reference ranges.
- Do not prescribe medication.
- Explain that a qualified healthcare professional
  should interpret the report.

Medical report:

{content}
"""

            with st.spinner("Analysing medical report..."):

                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=500,
                    temperature=0.3
                )

            summary = response.choices[0].message.content

            st.subheader("📌 Report Summary / Insights")
            st.write(summary)

            st.caption(
                "Educational demonstration only. "
                "Please consult a qualified healthcare "
                "professional for interpretation."
            )

        except Exception:
            st.error(
                "AI report analysis is temporarily unavailable. "
                "Please try again later."
            )

            st.markdown(
                "**Project Developer:** Emmanuel Olonisakin"
            )
            st.markdown(
                "**Contact:** "
                "[olonisakinemmanuel5@gmail.com]"
                "(mailto:olonisakinemmanuel5@gmail.com)"
            )
