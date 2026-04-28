"""Thin CLI front-end for iterative teacher questions against local Gemma retrieval."""

from __future__ import annotations

import argparse

from gemma_teacher.teacher import TurkishGradeFiveTeacher


def main() -> None:
    """Parses stdin-friendly flags and streams model output for quick demos."""

    parser = argparse.ArgumentParser(
        description="Gemma öğretmen sohbeti (örnek komut satırı arayüzü)."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Öğrencinin sorduğu soru metni.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="pgvector benzerlik aramasında kaç parça getirileceği.",
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help="Gemma çıktısı üzerindeki düşünme bloklarını açmak için seçin.",
    )
    arguments = parser.parse_args()
    tutor_instance = TurkishGradeFiveTeacher()
    parsed_generation_payload_object, continuation_text_span = tutor_instance.answer_using_retrieval(
        arguments.prompt,
        top_k_recent_chunks=arguments.top_k,
        enable_thinking=arguments.enable_thinking,
    )
    print(parsed_generation_payload_object)
    print(continuation_text_span.strip())

