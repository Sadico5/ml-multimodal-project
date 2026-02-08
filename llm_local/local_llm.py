"""
Модуль для работы с локальной языковой моделью (LLM)
Адаптировано для Python 3.14
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from typing import Dict, List, Optional, Union
import warnings
warnings.filterwarnings('ignore')


class LocalLLM:
    """
    Класс для работы с локальной языковой моделью
    Поддерживает модели размером 2-8B параметров
    Адаптировано для работы без TensorFlow (для Python 3.14)
    """

    def __init__(self, model_name: str = "microsoft/phi-2",
                 use_8bit: bool = False, use_4bit: bool = False,
                 max_memory: Optional[Dict] = None):
        """
        Инициализация локальной LLM

        Args:
            model_name: Название модели на Hugging Face Hub
            use_8bit: Использовать 8-битную квантизацию (экономия памяти)
            use_4bit: Использовать 4-битную квантизацию (еще больше экономии)
            max_memory: Ограничение памяти для разных устройств
        """
        print(f"Загрузка локальной языковой модели: {model_name}")

        self.model_name = model_name
        self.use_8bit = use_8bit
        self.use_4bit = use_4bit

        # Определяем параметры загрузки в зависимости от доступной памяти
        load_kwargs = {}

        # Настройка квантизации для экономии памяти
        if use_4bit:
            try:
                from transformers import BitsAndBytesConfig
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True
                )
                print("Используется 4-битная квантизация")
            except ImportError:
                print("⚠ Библиотека bitsandbytes не установлена. Установите: pip install bitsandbytes")
                use_4bit = False

        elif use_8bit:
            load_kwargs["load_in_8bit"] = True
            print("Используется 8-битная квантизация")

        # Настройка устройства
        if torch.cuda.is_available():
            device_map = "auto"
            print(f"Обнаружена CUDA, использование GPU")
        else:
            device_map = None
            load_kwargs["torch_dtype"] = torch.float32
            print("Используется CPU")

        # Загружаем токенизатор
        print("Загрузка токенизатора...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side="left"
        )

        # Устанавливаем pad_token если его нет
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Загружаем модель
        print("Загрузка модели... (это может занять несколько минут)")
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                device_map=device_map,
                **load_kwargs
            )
            print("Модель успешно загружена!")
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            print("Попытка загрузки облегченной версии...")
            self._load_fallback_model()

        # Создаем конвейер для удобства
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device=0 if torch.cuda.is_available() else -1
        )

        # Информация о модели
        self._print_model_info()

    def _load_fallback_model(self):
        """Загрузка fallback модели (более легкой)"""
        try:
            # Пробуем более легкую модель
            fallback_model = "microsoft/phi-1_5"
            print(f"Загружаем облегченную модель: {fallback_model}")

            self.model = AutoModelForCausalLM.from_pretrained(
                fallback_model,
                torch_dtype=torch.float32,
                trust_remote_code=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                fallback_model,
                trust_remote_code=True
            )
            self.model_name = fallback_model
        except Exception as e:
            print(f"Критическая ошибка: {e}")
            raise

    def _print_model_info(self):
        """Вывод информации о загруженной модели"""
        print("\n" + "=" * 60)
        print("ИНФОРМАЦИЯ О МОДЕЛИ:")
        print(f"Название: {self.model_name}")
        print(f"Параметров: ~{self._estimate_model_size():,}")
        print(f"Устройство: {'GPU' if torch.cuda.is_available() else 'CPU'}")
        print(f"Квантизация: {self._get_quantization_info()}")
        print("=" * 60 + "\n")

    def _estimate_model_size(self) -> int:
        """Оценка размера модели в миллиардах параметров"""
        size_mapping = {
            "phi-2": 2.7,
            "phi-1_5": 1.3,
            "llama-7b": 7,
            "llama-13b": 13,
            "mistral-7b": 7,
            "gemma-2b": 2
        }

        for key, size in size_mapping.items():
            if key in self.model_name.lower():
                return int(size * 1000)  # в миллионах

        # Дефолтная оценка по названию
        if "7b" in self.model_name.lower():
            return 7000
        elif "2b" in self.model_name.lower():
            return 2000
        elif "13b" in self.model_name.lower():
            return 13000
        else:
            return 2700  # phi-2 по умолчанию

    def _get_quantization_info(self) -> str:
        """Информация о квантизации"""
        if self.use_4bit:
            return "4-bit"
        elif self.use_8bit:
            return "8-bit"
        else:
            return "нет (полная точность)"

    def generate(self,
                 prompt: str,
                 max_length: int = 200,
                 temperature: float = 0.7,
                 top_p: float = 0.9,
                 repetition_penalty: float = 1.1,
                 num_return_sequences: int = 1) -> Dict:
        """
        Генерация текста по промпту

        Args:
            prompt: Входной текст
            max_length: Максимальная длина генерируемого текста
            temperature: Температура (контролирует случайность)
            top_p: Top-p sampling параметр
            repetition_penalty: Штраф за повторения
            num_return_sequences: Количество вариантов ответа

        Returns:
            Словарь с результатами генерации
        """
        print(f"\nГенерация ответа для промпта: '{prompt[:50]}...'")

        try:
            # Используем конвейер для генерации
            outputs = self.pipe(
                prompt,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                num_return_sequences=num_return_sequences,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

            # Обрабатываем результаты
            generated_texts = []
            for i, output in enumerate(outputs):
                generated_text = output['generated_text'][len(prompt):].strip()
                generated_texts.append({
                    "sequence": i + 1,
                    "text": generated_text,
                    "full_text": output['generated_text'],
                    "tokens_count": len(self.tokenizer.encode(output['generated_text']))
                })

            return {
                "prompt": prompt,
                "generated_texts": generated_texts,
                "parameters": {
                    "max_length": max_length,
                    "temperature": temperature,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty
                },
                "model_info": {
                    "name": self.model_name,
                    "device": "GPU" if torch.cuda.is_available() else "CPU",
                    "quantization": self._get_quantization_info()
                },
                "status": "success"
            }

        except Exception as e:
            return {
                "prompt": prompt,
                "error": str(e),
                "status": "error"
            }

    def chat(self,
             system_prompt: str = "Ты полезный AI ассистент.",
             max_turns: int = 10):
        """
        Интерактивный чат с моделью

        Args:
            system_prompt: Системный промпт
            max_turns: Максимальное количество turns диалога
        """
        print("\n" + "=" * 60)
        print("ИНТЕРАКТИВНЫЙ ЧАТ С ЛОКАЛЬНОЙ LLM")
        print("=" * 60)
        print(f"Модель: {self.model_name}")
        print(f"Системный промпт: {system_prompt}")
        print("Введите 'quit' для выхода")
        print("=" * 60)

        # Начальный контекст
        messages = [{"role": "system", "content": system_prompt}]

        for turn in range(max_turns):
            try:
                # Получаем ввод пользователя
                user_input = input(f"\n[Вы, turn {turn+1}]: ").strip()

                if user_input.lower() in ['quit', 'exit', 'выход']:
                    print("Завершение чата...")
                    break

                if not user_input:
                    print("Пожалуйста, введите сообщение.")
                    continue

                # Добавляем сообщение пользователя
                messages.append({"role": "user", "content": user_input})

                # Формируем промпт для модели
                prompt = self._format_chat_prompt(messages)

                # Генерируем ответ
                print(f"[Модель]: ", end="", flush=True)

                result = self.generate(
                    prompt=prompt,
                    max_length=300,
                    temperature=0.8,
                    top_p=0.95
                )

                if result["status"] == "success":
                    assistant_response = result["generated_texts"][0]["text"]
                    print(assistant_response)

                    # Добавляем ответ в историю
                    messages.append({"role": "assistant", "content": assistant_response})
                else:
                    print(f"Ошибка: {result.get('error', 'Неизвестная ошибка')}")

            except KeyboardInterrupt:
                print("\n\nЧат прерван пользователем.")
                break
            except Exception as e:
                print(f"\nОшибка: {e}")

        print("\n" + "=" * 60)
        print("Чат завершен.")
        print(f"Всего сообщений: {len(messages) - 1}")  # минус системный промпт
        print("=" * 60)

    def _format_chat_prompt(self, messages: List[Dict]) -> str:
        """Форматирование сообщений чата в промпт"""
        formatted = ""

        for msg in messages:
            if msg["role"] == "system":
                formatted += f"System: {msg['content']}\n\n"
            elif msg["role"] == "user":
                formatted += f"Human: {msg['content']}\n"
            elif msg["role"] == "assistant":
                formatted += f"Assistant: {msg['content']}\n"

        formatted += "Assistant: "
        return formatted

    def batch_generate(self,
                      prompts: List[str],
                      **kwargs) -> List[Dict]:
        """
        Пакетная генерация текста

        Args:
            prompts: Список промптов
            **kwargs: Дополнительные параметры генерации

        Returns:
            Список результатов
        """
        results = []
        for i, prompt in enumerate(prompts):
            print(f"Обработка промпта {i+1}/{len(prompts)}...")
            result = self.generate(prompt, **kwargs)
            results.append(result)

        return results


def run_example():
    """Пример использования локальной LLM"""
    print("\n" + "=" * 60)
    print("ПРИМЕР: Локальная языковая модель (LLM)")
    print("=" * 60)

    try:
        # Инициализируем модель (используем легкую версию для демо)
        print("Инициализация модели...")

        # Для демонстрации используем параметры для экономии памяти
        llm = LocalLLM(
            model_name="microsoft/phi-2",
            use_4bit=False,  # Поставьте True если установлен bitsandbytes
            use_8bit=False
        )

        # Пример 1: Простая генерация
        print("\n1. ПРОСТАЯ ГЕНЕРАЦИЯ ТЕКСТА:")
        print("-" * 40)

        prompt = "Объясни, что такое машинное обучение, в двух предложениях."
        result = llm.generate(prompt, max_length=150, temperature=0.7)

        if result["status"] == "success":
            print(f"Промпт: {prompt}")
            print(f"\nОтвет модели:\n{result['generated_texts'][0]['text']}")
            print(f"\nПараметры: temperature={result['parameters']['temperature']}")
        else:
            print(f"Ошибка: {result.get('error')}")

        # Пример 2: Создание контента
        print("\n\n2. СОЗДАНИЕ КОНТЕНТА:")
        print("-" * 40)

        creative_prompt = "Напиши короткий рассказ (3-4 предложения) о роботе, который учится готовить."
        creative_result = llm.generate(creative_prompt, temperature=0.9, max_length=200)

        if creative_result["status"] == "success":
            print(f"Промпт: {creative_prompt}")
            print(f"\nРассказ:\n{creative_result['generated_texts'][0]['text']}")

        # Пример 3: Интерактивный чат (опционально)
        print("\n\n3. ИНФОРМАЦИЯ О МОДЕЛИ:")
        print("-" * 40)

        print(f"Название модели: {llm.model_name}")
        print(f"Размер: ~{llm._estimate_model_size()/1000:.1f}B параметров")
        print(f"Устройство: {'GPU' if torch.cuda.is_available() else 'CPU'}")
        print(f"Квантизация: {llm._get_quantization_info()}")

        # Предложение начать чат
        print("\n" + "=" * 60)
        start_chat = input("Начать интерактивный чат? (y/n): ").strip().lower()

        if start_chat == 'y':
            llm.chat(
                system_prompt="Ты полезный AI ассистент, который помогает с учебными заданиями по машинному обучению.",
                max_turns=5
            )

        print("\n" + "=" * 60)
        print("Демонстрация локальной LLM завершена!")
        print("=" * 60)

    except Exception as e:
        print(f"\nОшибка при работе с LLM: {e}")
        print("\nВозможные решения:")
        print("1. Убедитесь, что установлен PyTorch 2.10.0+")
        print("2. Проверьте наличие свободной памяти (минимум 4GB RAM)")
        print("3. Для 4-bit квантизации установите: pip install bitsandbytes")
        print("4. Попробуйте более легкую модель: 'microsoft/phi-1_5'")


if __name__ == "__main__":
    run_example()