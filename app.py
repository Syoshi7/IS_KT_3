import gradio as gr
import pickle
import numpy as np

# Загружаем модель и скейлер
try:
    with open('models/best_model.pkl', 'rb') as f:
        data = pickle.load(f)
        model = data['model']
        scaler = data['scaler']
except FileNotFoundError:
    print("Ошибка: Модель не найдена. Пожалуйста, сначала запустите train.py")
    exit()

def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age):
    features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)[0]
    return "Высокий риск диабета" if prediction == 1 else "Низкий риск диабета"

if __name__ == "__main__":
    iface = gr.Interface(
        fn=predict_diabetes,
        inputs=["number"] * 8,
        outputs="text",
        title="Диагностика диабета",
        description="Введите клинические показатели для оценки риска наличия диабета."
    )
    iface.launch()
