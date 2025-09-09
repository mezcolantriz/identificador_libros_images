import cv2
import requests
from ultralytics import YOLO
from PIL import Image
from transformers import pipeline


print("Cargando el modelo YOLOv8 para detección de objetos...")

detection_model = YOLO("yolov8n.pt")  # Modelo preentrenado YOLOv8n

detection_model = YOLO("yolov8n.pt")
print("Modelo de detección cargado exitosamente.")

print("Cargando el modelo de OCR de Hugging Face...")
# Cargamos el modelo de OCR. 'trocr-base-printed' es una excelente opción
# para texto impreso. Hay otros modelos que puedes probar en el Hub.
try:
    ocr_pipeline = pipeline("image-to-text", model="microsoft/trocr-base-printed")
    print("Modelo de OCR cargado exitosamente.")
except Exception as e:
    print(f"Error al cargar el modelo de Hugging Face: {e}")
    exit()

# Iniciamos la captura de video desde la cámara web.
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: No se pudo abrir la cámara.")
    exit()

