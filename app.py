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
    model = None
    scaler = None

def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age):
    if model is None or scaler is None:
        return "Ошибка: Модель не найдена."
    features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
    scaled_features = scaler.transform(features)
    prediction = model.predict(scaled_features)[0]
    return "Высокий риск диабета" if prediction == 1 else "Низкий риск диабета"

iface = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies (Беременности)", value=0),
        gr.Number(label="Glucose (Глюкоза)", value=120),
        gr.Number(label="Blood Pressure (Кровяное давление)", value=70),
        gr.Number(label="Skin Thickness (Толщина кожи)", value=20),
        gr.Number(label="Insulin (Инсулин)", value=79),
        gr.Number(label="BMI (Индекс массы тела)", value=25.0),
        gr.Number(label="Diabetes Pedigree Function (Функция наследственности)", value=0.5),
        gr.Number(label="Age (Возраст)", value=33),
    ],
    outputs="text",
    title="Диагностика диабета",
    description="Введите клинические показатели для оценки риска наличия диабета."
)

if __name__ == "__main__":
    iface.launch(share=False)
