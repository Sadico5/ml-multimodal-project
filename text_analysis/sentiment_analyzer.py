"""
Модуль анализа тональности текста с использованием Hugging Face
"""

from transformers import pipeline
import torch
from typing import List, Dict, Union
import numpy as np


class SentimentAnalyzer:
    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"):
        print(f"Загрузка модели анализа тональности: {model_name}")

        self.classifier = pipeline(
            "sentiment-analysis",
            model=model_name,
            device=0 if torch.cuda.is_available() else -1
        )

        print("Модель загружена!")

    def analyze(self, text: Union[str, List[str]]) -> Dict:
        results = self.classifier(text)

        formatted_results = []
        texts = [text] if isinstance(text, str) else text

        for i, result in enumerate(results):
            formatted_results.append({
                "text": texts[i],
                "sentiment": result['label'],
                "confidence": float(result['score']),
                "is_positive": result['label'] == 'POSITIVE'
            })

        return {
            "results": formatted_results,
            "model": self.classifier.model.name_or_path,
            "framework": "Hugging Face Transformers"
        }


def run_example():
    print("\n" + "=" * 60)
    print("ПРИМЕР: Анализ тональности текста")
    print("=" * 60)

    analyzer = SentimentAnalyzer()

    sample_texts = [
        "I love this product! It's absolutely amazing!",
        "This is the worst service I've ever experienced.",
        "The movie was okay, nothing special.",
        "Customer support was very helpful and friendly."
    ]

    print("\nАнализируем тексты:")
    print("-" * 40)

    results = analyzer.analyze(sample_texts)

    for result in results["results"]:
        emoji = "😊" if result['is_positive'] else "😠"
        print(f"{emoji} {result['text'][:50]}...")
        print(f"  → {result['sentiment']} ({result['confidence']:.2%})")
        print()

    print(f"Модель: {results['model']}")
    print(f"Фреймворк: {results['framework']}")
    print("\n✓ Пример выполнен успешно!")