import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image
from transformers import pipeline

# Carga el modelo de detección de objetos (YOLOv8n)
detection_model = YOLO('yolov8n.pt')

# Carga el modelo de reconocimiento de texto de Hugging Face
# TrOCR es un modelo optimizado para OCR.
ocr_pipeline = pipeline("image-to-text", model="microsoft/trocr-base-printed")

# Ruta de la imagen de prueba en tu sistema local
image_path = r'C:\Users\solan\Desktop\código\identificadorlibros\identificador_libros_images\data\image.png'

# Carga la imagen local con OpenCV
image = cv2.imread(image_path)

if image is not None:
    # Realiza la detección
    # La clase 5 corresponde a 'book' en el conjunto de datos COCO
    results = detection_model(image, classes=[5]) 
    
    # Flag para verificar si se detectó un libro
    book_detected = False

    # Procesa las detecciones
    for r in results:
        boxes = r.boxes
        if boxes.xyxy.shape[0] > 0:
            book_detected = True
            # Obtiene las coordenadas del primer libro detectado
            box = boxes.xyxy[0]
            x1, y1, x2, y2 = map(int, box[:4])

            # Recorta la imagen de la portada del libro
            book_roi = image[y1:y2, x1:x2]
            
            # Convierte la imagen a formato PIL para el modelo de Hugging Face
            pil_image = Image.fromarray(cv2.cvtColor(book_roi, cv2.COLOR_BGR2RGB))
            
            # Realiza el reconocimiento de texto
            text_result = ocr_pipeline(pil_image)
            recognized_text = text_result[0]['generated_text']

            print(f"Texto reconocido en la portada: {recognized_text}")

            # Dibuja un recuadro verde alrededor del libro
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, "Book", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    if not book_detected:
        print("No se detectó ningún libro en la imagen. No se pudo realizar el recorte.")

    # Muestra los resultados en una ventana
    cv2.imshow("Identificador de Libros", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print(f"Error: No se pudo cargar la imagen desde la ruta: {image_path}")
