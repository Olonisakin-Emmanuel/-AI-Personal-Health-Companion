import os
import streamlit as st
from openai import OpenAI


def get_openai_client():
    """
    Get an OpenAI client using environment variables
    or Streamlit Community Cloud Secrets.
    """

    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets.get("OPENAI_API_KEY")
        except Exception:
            api_key = None

    if not api_key:
        return None

    try:
        return OpenAI(api_key=api_key)
    except Exception:
        return None