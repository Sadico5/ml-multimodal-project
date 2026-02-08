import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from config import TASKS_CONFIG
import importlib


def print_header():
    print("=" * 70)
    print(" " * 20 + "МУЛЬТИМОДАЛЬНЫЙ ML ПРОЕКТ")
    print("=" * 70)
    print("Демонстрация 5 задач с использованием готовых ML моделей")
    print(f"Python: {sys.version}")
    print("=" * 70)


def run_task(task_key):
    if task_key not in TASKS_CONFIG:
        print(f"Неизвестная задача: {task_key}")
        return False

    config = TASKS_CONFIG[task_key]

    print(f"\n▶ Запуск: {config['name']}")
    print(f"  Модуль: {config['module']}")
    print(f"  Фреймворк: {config['framework']}")
    print(f"  Модель: {config['model']}")
    print("-" * 60)

    try:
        # Динамический импорт модуля
        module = importlib.import_module(config['module'])

        # Запуск примера
        if hasattr(module, 'run_example'):
            module.run_example()
        else:
            print(f"В модуле {config['module']} нет функции run_example()")

        return True

    except Exception as e:
        print(f"Ошибка при выполнении задачи: {e}")
        return False


def run_all_tasks():
    print("\n" + "=" * 70)
    print("ЗАПУСК ВСЕХ ЗАДАЧ")
    print("=" * 70)

    results = {}

    for task_key in TASKS_CONFIG.keys():
        print(f"\n{'=' * 60}")
        print(f"ЗАДАЧА: {task_key.upper()}")
        print(f"{'=' * 60}")

        success = run_task(task_key)
        results[task_key] = success

        if success:
            print(f"Задача '{task_key}' выполнена успешно")
        else:
            print(f"Задача '{task_key}' завершилась с ошибкой")

        # Пауза между задачами
        if task_key != list(TASKS_CONFIG.keys())[-1]:
            input("\nНажмите Enter для продолжения...")

    # Вывод итогов
    print("\n" + "=" * 70)
    print("ИТОГИ ВЫПОЛНЕНИЯ:")
    print("=" * 70)

    successful = sum(1 for success in results.values() if success)
    total = len(results)

    print(f"Успешно выполнено: {successful}/{total} задач")

    for task_key, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {TASKS_CONFIG[task_key]['name']}")

    return all(results.values())


def main():
    print_header()

    while True:
        print("\n" + "=" * 70)
        print("МЕНЮ:")
        print("1.Анализ тональности текста")
        print("2.Преобразование речи в текст")
        print("3.Классификация изображений")
        print("4.Детекция объектов на видео")
        print("5.Локальная языковая модель")
        print("6.Запуск всех задач")
        print("0.Выход")
        print("=" * 70)

        choice = input("\nВыберите действие (0-8): ").strip()

        if choice == "1":
            run_task("text_analysis")
        elif choice == "2":
            run_task("audio_processing")
        elif choice == "3":
            run_task("image_processing")
        elif choice == "4":
            run_task("video_processing")
        elif choice == "5":
            run_task("llm")
        elif choice == "6":
            run_all_tasks()
        elif choice == "0":
            print("\nВыход из программы...")
            break
        else:
            print("Неверный выбор!")

        input("\nНажмите Enter для возврата в меню...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nПрограмма завершена пользователем")
    except Exception as e:
        print(f"\n Критическая ошибка: {e}")