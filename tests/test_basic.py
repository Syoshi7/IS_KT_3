import os
import pytest
import sys

# Добавляем родительскую директорию в путь для импорта
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_model_exists():
    assert os.path.exists('models/best_model.pkl'), "Модель не найдена, запустите train.py"

def test_data_exists():
    assert os.path.exists('data/diabetes.csv'), "Датасет не найден, убедитесь что данные находятся в папке data"
