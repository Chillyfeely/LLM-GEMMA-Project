"""Combines retrieval over Postgres vectors with Gemma completions via Ollama or local transformers."""

from __future__ import annotations

from typing import Any

from gemma_teacher.config import Settings, load_settings_from_env
from gemma_teacher.constants import GEMMA_4_MODEL_ID
from gemma_teacher.db import open_connection
from gemma_teacher.ollama_inference import (
    fetch_chat_reply_from_ollama,
    verify_ollama_runtime_reachable,
)
from gemma_teacher.vector_rag.embeddings import build_genai_client
from gemma_teacher.vector_rag.retrieve import (
    assemble_user_message,
    build_retrieval_context_for_question,
)

SYSTEM_PROMPT_FOR_TURKISH_GRADE_FIVE_SCIENCES = (
    "Sen Türkiye müfredatında 5. sınıfa yardımcı olan bir fen ve sosyal bilgiler öğretmenidirsin. "
    "Kısa, anlaşılır ve doğru bir Türkçe ile konuş. "
    "Yanıtlarında yalnızca sana iletilmiş Metin Özetleri ve kitap uyumunu temel al. "
    "Bu özetlerin dışında kesin gerçek uydurmak yerine doğruyu bilmediğini söyle. "
    "Öğrenciyi yönlendirirken yürütme becerisi adı verilen deney tasarımı ve çıkarım "
    "gibi becerileri desteklemek için gerektiği kadar küçük adımla rehberlik et."
)


def _resolve_generation_torch_device(language_model_object: Any) -> Any:
    """Resolves the tensor placement used when streaming Gem logits during HF decode."""

    import torch

    device_attribute_maybe = getattr(language_model_object, "device", None)
    if isinstance(device_attribute_maybe, torch.device):
        return device_attribute_maybe
    first_parameter_tensor = next(language_model_object.parameters())
    return first_parameter_tensor.device


class TurkishGradeFiveTeacher:
    """Wraps RAG grounding with either Hugging Face weights or Ollama-served Gemma completions."""

    def __init__(self, runtime_settings: Settings | None = None):
        """Hydrates immutable settings controlling backend selection and datastore credentials."""

        self.runtime_settings_object = runtime_settings or load_settings_from_env(
            required_google_key=True,
        )
        self.processor_object = None
        self.language_model_object = None

    def preload_model_weights(self) -> None:
        """Touches whichever backend backs generation so startup fails fast."""

        if self.runtime_settings_object.inference_backend == "ollama":
            verify_ollama_runtime_reachable(self.runtime_settings_object)
            return
        self._lazy_load_transformers_stack()

    def _lazy_load_transformers_stack(self) -> None:
        """Initializes Gemma multimodal transformers objects only once per process."""

        if self.processor_object is not None and self.language_model_object is not None:
            return

        from transformers import AutoModelForCausalLM, AutoProcessor

        from gemma_teacher.device_placement import resolve_gemma_causal_lm_device_map

        self.processor_object = AutoProcessor.from_pretrained(GEMMA_4_MODEL_ID)
        placement_descriptor = resolve_gemma_causal_lm_device_map()
        self.language_model_object = AutoModelForCausalLM.from_pretrained(
            GEMMA_4_MODEL_ID,
            dtype="auto",
            device_map=placement_descriptor,
        )

    def answer_using_retrieval(
        self,
        student_question_text: str,
        top_k_recent_chunks: int = 8,
        *,
        enable_thinking: bool = False,
        max_new_tokens: int = 1024,
    ) -> tuple[Any, str]:
        """Runs retrieval embeddings and finishes with Ollama or local Gemma logits."""

        postgres_connection_handle = open_connection(self.runtime_settings_object)
        gemini_embeddings_client_instance = build_genai_client(
            self.runtime_settings_object.google_api_key,
        )
        assembled_user_turn_text = ""
        try:
            retrieval_context_bulk_text = build_retrieval_context_for_question(
                postgres_connection_handle,
                gemini_embeddings_client_instance,
                student_question_text,
                top_k=top_k_recent_chunks,
            )
            assembled_user_turn_text = assemble_user_message(
                student_question_text,
                retrieval_context_bulk_text,
            )
        finally:
            postgres_connection_handle.close()

        conversation_messages_structure = [
            {"role": "system", "content": SYSTEM_PROMPT_FOR_TURKISH_GRADE_FIVE_SCIENCES},
            {"role": "user", "content": assembled_user_turn_text},
        ]

        if self.runtime_settings_object.inference_backend == "ollama":
            parsed_payload_object, assistant_plain_text = fetch_chat_reply_from_ollama(
                self.runtime_settings_object,
                conversation_messages_structure,
                max_new_tokens,
            )
            return parsed_payload_object, assistant_plain_text

        self._lazy_load_transformers_stack()
        assert self.processor_object is not None
        assert self.language_model_object is not None

        import torch

        templated_prompt_string = self.processor_object.apply_chat_template(
            conversation_messages_structure,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        generation_device = _resolve_generation_torch_device(self.language_model_object)
        tokenizer_output_bundle = self.processor_object(
            text=templated_prompt_string,
            return_tensors="pt",
        ).to(generation_device)
        incoming_sequence_length_integer = tokenizer_output_bundle["input_ids"].shape[-1]
        with torch.no_grad():
            generated_tokens_tensor = self.language_model_object.generate(
                **tokenizer_output_bundle,
                max_new_tokens=max_new_tokens,
            )
        newly_generated_fragment = generated_tokens_tensor[0][incoming_sequence_length_integer:]
        decoded_continue_span_string = self.processor_object.decode(
            newly_generated_fragment,
            skip_special_tokens=False,
        )
        parsed_generation_payload = self.processor_object.parse_response(
            decoded_continue_span_string,
        )
        return parsed_generation_payload, decoded_continue_span_string
