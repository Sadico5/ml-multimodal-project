import os
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
from pathlib import Path

# Базовые пути
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# Создание директорий
for dir_path in [DATA_DIR, MODELS_DIR]:
    dir_path.mkdir(exist_ok=True)

# Конфигурация задач
TASKS_CONFIG = {
    "text_analysis": {
        "name": "Анализ тональности текста",
        "module": "text_analysis.sentiment_analyzer",
        "framework": "Hugging Face Transformers",
        "model": "distilbert-base-uncased-finetuned-sst-2-english",
        "description": "Определение эмоциональной окраски текста"
    },
    "audio_processing": {
        "name": "Преобразование речи в текст",
        "module": "audio_processing.speech_to_text",
        "framework": "Hugging Face Transformers",
        "model": "openai/whisper-tiny",
        "description": "Транскрипция аудиозаписей"
    },
    "image_processing": {
        "name": "Классификация изображений",
        "module": "image_processing.image_classifier",
        "framework": "PyTorch torchvision",
        "model": "resnet50",
        "description": "Распознавание объектов на изображениях"
    },
    "video_processing": {
        "name": "Детекция объектов на видео",
        "module": "video_processing.object_detector",
        "framework": "Hugging Face Transformers",
        "model": "facebook/detr-resnet-50",
        "description": "Обнаружение и отслеживание объектов в видео"
    },
    "llm": {
        "name": "Локальная языковая модель",
        "module": "llm_local.local_llm",
        "framework": "Hugging Face Transformers",
        "model": "microsoft/phi-2",
        "description": "Генерация и понимание текста"
    }
}

# Настройки API
API_CONFIG = {
    "title": "ML Multimodal API",
    "description": "API для доступа к ML моделям проекта",
    "version": "1.0.0",
    "host": "localhost",
    "port": 8000,
    "debug": True
}

# Пути к данным
DATA_PATHS = {
    "text": DATA_DIR / "sample_texts",
    "images": DATA_DIR / "sample_images",
    "audio": DATA_DIR / "sample_audio",
    "videos": DATA_DIR / "sample_videos"
}

# Настройки логгирования
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": BASE_DIR / "project.log"
}