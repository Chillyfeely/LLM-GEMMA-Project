"""Streamlit chat shell that keeps Gemma resident across chat turns."""

from __future__ import annotations

from typing import Any

import streamlit as st

from gemma_teacher.config import load_settings_from_env


def normalize_assistant_text(parsed_generation_payload_object: Any) -> str:
    """
    Builds a concise assistant string from processors that emit dict payloads or wrappers.
    """

    if parsed_generation_payload_object is None:
        return ""
    if isinstance(parsed_generation_payload_object, dict):
        content_value_candidate = parsed_generation_payload_object.get("content")
        if isinstance(content_value_candidate, str):
            return content_value_candidate.strip()
    textual_attribute_candidate = getattr(
        parsed_generation_payload_object,
        "text",
        None,
    )
    if isinstance(textual_attribute_candidate, str) and textual_attribute_candidate.strip():
        return textual_attribute_candidate.strip()
    return str(parsed_generation_payload_object).strip()


def strip_model_suffix_tokens(display_text: str) -> str:
    """Removes common Gemma template suffix glyphs that distract inside the chat bubble."""

    cleaned_text = display_text.strip()
    for suffix_token in ("<turn|>", "</s>"):
        if cleaned_text.endswith(suffix_token):
            cleaned_text = cleaned_text[: -len(suffix_token)].strip()
    return cleaned_text


@st.cache_resource(show_spinner="Öğretmen oturumu (Ollama veya yerel) hazırlanıyor...")
def singleton_teacher_bundle():
    """
    Returns one TurkishGradeFiveTeacher per Streamlit worker process.

    Retrieval nesnesi tekrar kullanılarak rerun maliyeti küçültülür.
    """

    from gemma_teacher.teacher import TurkishGradeFiveTeacher

    constructed_teacher_instance = TurkishGradeFiveTeacher()
    constructed_teacher_instance.preload_model_weights()
    return constructed_teacher_instance


def main_streamlit_shell() -> None:
    """Renders headings, sidebar controls, and conversational history wired to retrieval."""

    st.set_page_config(
        page_title="Gemma Öğretmen",
        layout="centered",
    )
    ui_settings_banner_object = load_settings_from_env(required_google_key=True)

    st.title("5. Sınıf Fen ve Sosyal Bilgiler (Gemma + RAG)")
    st.caption(
        "PostgreSQL vectörleri + Gemini embedding ile arama yapılır; yanıtlar seçtiğiniz arka uca gider."
    )

    if ui_settings_banner_object.inference_backend == "ollama":
        st.info(
            f"Üretici: **Ollama · {ui_settings_banner_object.ollama_model} · "
            f"{ui_settings_banner_object.ollama_host}** — `ollama pull {ui_settings_banner_object.ollama_model}` "
            "ile modelin hazır olduğundan emin olun."
        )
    else:
        try:
            import torch

            if torch.cuda.is_available():
                total_mem_gib = torch.cuda.get_device_properties(0).total_memory // (1024**3)
                st.success(
                    f"CUDA aktif · {torch.cuda.get_device_name(0)} · ~{total_mem_gib} GiB "
                    "(Transformers yerel çalıştırma)"
                )
            else:
                st.warning("CUDA yok; yerel çalıştırma CPU’da yavaş olabilir.")
        except ImportError:
            st.warning("PyTorch yok; GEMMA_INFERENCE_BACKEND=transformers için torch gerekir.")

    tutor_handle = singleton_teacher_bundle()

    with st.sidebar:
        st.header("Denetçi")
        top_k_chunks_integer = st.slider(
            "RAG parça sayısı (top-k)",
            min_value=1,
            max_value=24,
            value=8,
        )
        max_new_tokens_integer = st.slider(
            "Üst jeton limiti (Ollama: num_predict, HF: max_new_tokens)",
            min_value=64,
            max_value=2048,
            value=1024,
            step=64,
        )
        thinking_toggle_state = st.toggle(
            "Düşünme çıktıları (yalnızca transformers)",
            value=False,
            disabled=ui_settings_banner_object.inference_backend != "transformers",
        )
        if ui_settings_banner_object.inference_backend != "transformers":
            st.caption("Ollama yolunda bu seçenek yok sayılır.")

    if "chat_rows" not in st.session_state:
        st.session_state.chat_rows = []

    for row_entry in st.session_state.chat_rows:
        with st.chat_message(row_entry["role"]):
            st.markdown(row_entry["body"])

    typed_prompt_candidate = st.chat_input("Soru sor (Türkçe)...")
    if not typed_prompt_candidate:
        return

    st.session_state.chat_rows.append({"role": "user", "body": typed_prompt_candidate})

    with st.chat_message("user"):
        st.markdown(typed_prompt_candidate)

    prepared_markdown_answer = ""

    thinking_flag_for_hf_only = False
    if ui_settings_banner_object.inference_backend == "transformers":
        thinking_flag_for_hf_only = thinking_toggle_state

    with st.chat_message("assistant"):
        with st.spinner("Kitaplardan seçiliyor ve yanıtlama yazılıyor..."):
            parsed_generation_payload_object, continuation_text_span_string = (
                tutor_handle.answer_using_retrieval(
                    typed_prompt_candidate,
                    top_k_recent_chunks=top_k_chunks_integer,
                    enable_thinking=thinking_flag_for_hf_only,
                    max_new_tokens=max_new_tokens_integer,
                )
            )
        prepared_markdown_answer = normalize_assistant_text(parsed_generation_payload_object)
        if not prepared_markdown_answer:
            prepared_markdown_answer = continuation_text_span_string
        prepared_markdown_answer = strip_model_suffix_tokens(prepared_markdown_answer)
        st.markdown(prepared_markdown_answer)

    st.session_state.chat_rows.append({"role": "assistant", "body": prepared_markdown_answer})


main_streamlit_shell()
