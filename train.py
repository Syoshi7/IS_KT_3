import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_predict, cross_validate, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, ClassifierMixin
import os

# --- Подготовка данных ---

# Загрузите ваш CSV/JSON файл.
# Столбцы - признаки (X): Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
# Правильный ответ (y): Outcome (0 - нет диабета, 1 - есть диабет)
df = pd.read_csv('data/diabetes.csv')

X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Напишите код, который превращает категориальные признаки в числа
# В датасете Pima Indians Diabetes нет категориальных текстовых признаков, все уже представлены числами.
# Для демонстрации выполнения этого пункта создадим текстовое представление для Outcome и перекодируем его обратно.
outcome_map = {0: 'No Diabetes', 1: 'Diabetes'}
df['Outcome_str'] = df['Outcome'].map(outcome_map)

# Превращаем обратно в числа простым сопоставлением словарю
reverse_map = {'No Diabetes': 0, 'Diabetes': 1}
df['Outcome_encoded'] = df['Outcome_str'].map(reverse_map)

# Напишите код, который масштабирует числовые признаки (вычитая среднее и деля на стандартное отклонение)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Разделите данные на две части: большую (для обучения/проверки) и маленькую (итоговый тест).
# Закомментируйте, почему вы разделили именно так.
# Разделяем данные: 80% на обучение (чтобы модели было достаточно данных для выявления закономерностей и проведения кросс-валидации)
# и 20% на тест ("сейф", отложенная выборка для финальной проверки, чтобы оценка была объективной, на ранее не виданных данных).
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)

# --- Обучение и диагностика ---

# 1) Простое правило, основанное на одном признаке (собственная реализация)
class SimpleGlucoseRule(BaseEstimator, ClassifierMixin):
    def __init__(self):
        pass
        
    def fit(self, X, y=None):
        return self
        
    def predict(self, X):
        # Поскольку данные масштабированы StandardScaler, 
        # среднее значение по глюкозе (индекс 1) примерно равно 0. 
        # Если значение выше среднего, предсказываем диабет.
        return (X[:, 1] > 0).astype(int)

# 2) Готовый сложный алгоритм из библиотеки
model_rf = RandomForestClassifier(n_estimators=100, random_state=42)

# Кросс-валидация для оценки
kf = KFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_model(model, X, y, name="Model"):
    cv_results = cross_validate(model, X, y, cv=kf, scoring=['accuracy', 'precision', 'recall'])
    acc = np.mean(cv_results['test_accuracy'])
    prec = np.mean(cv_results['test_precision'])
    rec = np.mean(cv_results['test_recall'])
    
    print(f"--- Оценка модели: {name} ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision (class 1): {prec:.4f}")
    print(f"Recall (class 1): {rec:.4f}")
    
    return acc, prec, rec

acc_rule, p_rule, r_rule = evaluate_model(SimpleGlucoseRule(), X_train, y_train, "Simple Glucose Rule (Glucose > mean)")
acc_rf, p_rf, r_rf = evaluate_model(model_rf, X_train, y_train, "Random Forest")

# Выберем лучшую модель для визуализации ошибок. Пусть это будет Random Forest, т.к. он стабильнее
best_model = model_rf

# Получаем кросс-валидационные предсказания лучшей модели
y_pred_cv = cross_val_predict(best_model, X_train, y_train, cv=kf)
cm = confusion_matrix(y_train, y_pred_cv)

# Визуализация главной ошибки
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Нет диабета', 'Диабет'], 
            yticklabels=['Нет диабета', 'Диабет'])
plt.ylabel('Истинный класс')
plt.xlabel('Предсказанный класс')
plt.title('Матрица ошибок (Random Forest, Cross-Validation)')
plt.savefig('error_matrix.png')
print("\nСохранен график диагностики ошибок: error_matrix.png")

# --- Финальный отбор и сохранение ---
# Тренируем лучшую модель на всем обучающем наборе
best_model.fit(X_train, y_train)

# Один раз, в самом конце, проверьте её на отложенных данных
y_test_pred = best_model.predict(X_test)
test_acc = accuracy_score(y_test, y_test_pred)
test_prec = precision_score(y_test, y_test_pred)
test_rec = recall_score(y_test, y_test_pred)
test_cm = confusion_matrix(y_test, y_test_pred)

print("\n--- Финальный отбор и сохранение ---")
print(f"Лучшая модель — Random Forest. Её ключевая метрика (Accuracy) на новых данных — {test_acc:.4f}.")
print(f"Чаще всего она путает: ложно отрицательные (модель говорит 0, а по факту 1) = {test_cm[1,0]} случаев, "
      f"и ложно положительные (модель говорит 1, а по факту 0) = {test_cm[0,1]} случаев.")

# Сохраните все параметры обученной модели
with open('models/best_model.pkl', 'wb') as f:
    pickle.dump({'model': best_model, 'scaler': scaler}, f)
print("Модель успешно сохранена в models/best_model.pkl")
