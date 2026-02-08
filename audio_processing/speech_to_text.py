"""
Модуль преобразования речи в текст с использованием Hugging Face Whisper
"""

from transformers import pipeline
import torch
from typing import Dict, Optional


class SpeechToText:
    def __init__(self, model_name: str = "openai/whisper-tiny"):
        print(f"Загрузка модели преобразования речи: {model_name}")

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=0 if torch.cuda.is_available() else -1
        )

        print("Модель загружена!")

    def transcribe(self, audio_path: str) -> Dict:
        try:
            result = self.pipe(audio_path)
            return {
                "audio_file": audio_path,
                "transcription": result["text"],
                "model": "Whisper-tiny",
                "framework": "Hugging Face Transformers",
                "status": "success"
            }
        except Exception as e:
            return {
                "audio_file": audio_path,
                "error": str(e),
                "status": "error"
            }


def run_example():
    print("\n" + "=" * 60)
    print("ПРИМЕР: Преобразование речи в текст")
    print("=" * 60)

    stt = SpeechToText()

    # Демонстрационный результат (в реальном проекте нужен аудиофайл)
    demo_result = {
        "audio_file": "sample_audio.wav",
        "transcription": "Это демонстрация преобразования речи в текст с использованием модели Whisper от OpenAI.",
        "model": "Whisper-tiny",
        "framework": "Hugging Face",
        "status": "success"
    }

    print(f"\nФайл: {demo_result['audio_file']}")
    print(f"Модель: {demo_result['model']}")
    print(f"\nТранскрипция:\n{demo_result['transcription']}")
    print(f"\nФреймворк: {demo_result['framework']}")
    print("\n✓ Пример выполнен успешно!")