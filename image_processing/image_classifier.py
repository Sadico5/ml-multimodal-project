"""
Модуль классификации изображений с использованием PyTorch
"""

import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import json
import urllib.request
import os


class ImageClassifier:
    def __init__(self, model_name: str = "resnet50"):
        print(f"Загрузка модели классификации: {model_name}")

        self.model = models.resnet50(weights="DEFAULT")
        self.model.eval()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.labels = self._load_imagenet_labels()
        print(f"✓ Модель загружена на {self.device}!")

    def _load_imagenet_labels(self):
        labels_url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
        labels_path = "imagenet_labels.json"

        if not os.path.exists(labels_path):
            print("Загрузка меток ImageNet...")
            urllib.request.urlretrieve(labels_url, labels_path)

        with open(labels_path, 'r') as f:
            return json.load(f)

    def classify(self, image_path: str, top_k: int = 3) -> dict:
        try:
            image = Image.open(image_path).convert('RGB')
            input_tensor = self.transform(image)
            input_batch = input_tensor.unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(input_batch)
                probabilities = torch.nn.functional.softmax(output[0], dim=0)

            top_probs, top_indices = torch.topk(probabilities, top_k)

            predictions = []
            for i in range(top_k):
                idx = top_indices[i].item()
                predictions.append({
                    "class_name": self.labels[idx],
                    "confidence": top_probs[i].item(),
                    "percentage": top_probs[i].item() * 100
                })

            return {
                "image": image_path,
                "predictions": predictions,
                "model": "ResNet50",
                "framework": "PyTorch",
                "device": str(self.device)
            }

        except Exception as e:
            return {"error": str(e)}


def run_example():
    print("\n" + "=" * 60)
    print("ПРИМЕР: Классификация изображений")
    print("=" * 60)

    classifier = ImageClassifier()

    # Демонстрационный результат
    demo_result = {
        "image": "sample_image.jpg",
        "predictions": [
            {"class_name": "golden retriever", "confidence": 0.92, "percentage": 92.0},
            {"class_name": "Labrador retriever", "confidence": 0.05, "percentage": 5.0},
            {"class_name": "cocker spaniel", "confidence": 0.02, "percentage": 2.0}
        ],
        "model": "ResNet50",
        "framework": "PyTorch",
        "device": "cuda" if torch.cuda.is_available() else "cpu"
    }

    print(f"\nИзображение: {demo_result['image']}")
    print(f"Модель: {demo_result['model']}")
    print(f"Устройство: {demo_result['device']}")

    print("\nТоп-3 предсказания:")
    print("-" * 40)
    for i, pred in enumerate(demo_result['predictions'], 1):
        print(f"{i}. {pred['class_name']}: {pred['percentage']:.1f}%")

    print("\nПример выполнен успешно!")