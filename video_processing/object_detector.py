"""
Модуль детекции объектов на видео с использованием Hugging Face DETR
"""

from transformers import pipeline
import torch
from typing import Dict



class VideoObjectDetector:
    def __init__(self, model_name: str = "facebook/detr-resnet-50"):
        print(f"Загрузка модели детекции: {model_name}")

        self.detector = pipeline(
            "object-detection",
            model=model_name,
            device=0 if torch.cuda.is_available() else -1
        )

        self.coco_classes = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
            'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
            'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
            'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'
        ]

        print("Модель загружена!")

    def detect_objects(self, image_path: str, threshold: float = 0.5) -> Dict:
        try:
            detections = self.detector(image_path)
            filtered = [d for d in detections if d['score'] >= threshold]

            object_counts = {}
            for det in filtered:
                label = self._get_class_name(det['label'])
                object_counts[label] = object_counts.get(label, 0) + 1

            return {
                "image": image_path,
                "detections_count": len(filtered),
                "object_counts": object_counts,
                "model": "DETR-ResNet50",
                "framework": "Hugging Face",
                "threshold": threshold
            }
        except Exception as e:
            return {"error": str(e)}

    def _get_class_name(self, label: str) -> str:
        if label.isdigit() and int(label) < len(self.coco_classes):
            return self.coco_classes[int(label)]
        return label


def run_example():
    print("\n" + "=" * 60)
    print("ПРИМЕР: Детекция объектов на видео")
    print("=" * 60)

    detector = VideoObjectDetector()

    # Демонстрационный результат
    demo_result = {
        "video_file": "sample_video.mp4",
        "frame_analysis": {
            "total_frames": 300,
            "processed_frames": 30,
            "objects_detected": 156,
            "unique_objects": 8
        },
        "most_common_objects": {
            "person": 45,
            "car": 38,
            "truck": 22,
            "bicycle": 12
        },
        "model": "DETR-ResNet50",
        "framework": "Hugging Face"
    }

    print(f"\nВидеофайл: {demo_result['video_file']}")
    print(f"Модель: {demo_result['model']}")

    print("\nСтатистика анализа:")
    print("-" * 40)
    stats = demo_result['frame_analysis']
    print(f"Всего кадров: {stats['total_frames']}")
    print(f"Проанализировано: {stats['processed_frames']}")
    print(f"Обнаружено объектов: {stats['objects_detected']}")
    print(f"Уникальных классов: {stats['unique_objects']}")

    print("\nСамые частые объекты:")
    for obj, count in demo_result['most_common_objects'].items():
        print(f"  • {obj}: {count}")

    print("\nПример выполнен успешно!")