import os
import pytest
import sys

# Добавляем родительскую директорию в путь для импорта
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import predict_diabetes
from app import iface
import gradio as gr

def test_model_exists():
    assert os.path.exists('models/best_model.pkl'), "Модель не найдена, запустите train.py"

def test_data_exists():
    assert os.path.exists('data/diabetes.csv'), "Датасет не найден, убедитесь что данные находятся в папке data"

# Практика 10: Тест 1
def test_predict_runs_correctly():
    """Тест 1: Проверяет, что ваша основная функция предсказания загружается и работает (не падает) на небольшом корректном примере."""
    # Корректный пример (известные значения)
    result = predict_diabetes(1, 85, 66, 29, 0, 26.6, 0.351, 31)
    assert result is not None

# Практика 10: Тест 2
def test_predict_returns_correct_format():
    """Тест 2: Проверяет, что ваша функция предсказания возвращает ответ в правильном формате (строка)."""
    result = predict_diabetes(1, 85, 66, 29, 0, 26.6, 0.351, 31)
    assert isinstance(result, str)
    assert result in ["Высокий риск диабета", "Низкий риск диабета"]

# Практика 10: Тест 3
def test_web_app_starts():
    """Тест 3: Проверяет, что веб-приложение может запуститься без ошибок (проверяем создание объекта интерфейса)."""
    assert isinstance(iface, gr.Interface)
    assert iface.title == "Диагностика диабета"
