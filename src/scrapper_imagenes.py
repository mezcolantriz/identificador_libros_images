import cv2
import os
import requests
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURACIÓN ---
api_key = os.getenv("PEXELS_API_KEY")
query = "literature book"
num_images = 50
save_dir = "dataset"
class_id = 0 # 0 para 'book'

# --- VARIABLES GLOBALES PARA EL ETIQUETADO ---
start_point = None
end_point = None
drawing = False
image_to_annotate = None
original_size = None
resized_image = None
new_width = 800
annotations = []

def draw_rectangle(event, x, y, flags, param):
    """
    Función de callback de OpenCV para manejar los eventos del ratón.
    Permite al usuario dibujar un recuadro en la imagen.
    """
    global start_point, end_point, drawing, resized_image

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x, y)
        end_point = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            end_point = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        if drawing:
            drawing = False
            end_point = (x, y)
            # Dibuja el recuadro final
            img_copy = resized_image.copy()
            cv2.rectangle(img_copy, start_point, end_point, (0, 255, 0), 2)
            cv2.imshow("Etiquetar libro (s: guardar, n: siguiente, q: salir)", img_copy)

            # Guarda la anotación en la lista global
            x_center = (start_point[0] + end_point[0]) / 2 / resized_image.shape[1]
            y_center = (start_point[1] + end_point[1]) / 2 / resized_image.shape[0]
            width_norm = abs(end_point[0] - start_point[0]) / resized_image.shape[1]
            height_norm = abs(end_point[1] - start_point[1]) / resized_image.shape[0]
            
            yolo_annotation = f"{class_id} {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}"
            annotations.append(yolo_annotation)
            
            # Reset de los puntos para la siguiente anotación en la misma imagen
            start_point = None
            end_point = None

def main():
    """
    Función principal para el scraping y la anotación de imágenes.
    """
    global image_to_annotate, resized_image, original_size, annotations

    if not api_key:
        print("Error: No se encontró la clave de API en el archivo .env. Por favor, asegúrate de que el archivo existe y contiene PEXELS_API_KEY=TU_CLAVE.")
        return

    base_url = 'https://api.pexels.com/v1/search'
    headers = {'Authorization': api_key}
    params = {'query': query, 'per_page': num_images}

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        os.makedirs(os.path.join(save_dir, "images"))
        os.makedirs(os.path.join(save_dir, "labels"))

    cv2.namedWindow("Etiquetar libro (s: guardar, n: siguiente, q: salir)")
    cv2.setMouseCallback("Etiquetar libro (s: guardar, n: siguiente, q: salir)", draw_rectangle)

    print("Usa el ratón para dibujar un recuadro. Presiona 's' para guardar, 'n' para la siguiente, 'q' para salir.")
    print("Para etiquetar múltiples objetos, dibuja el recuadro del primer objeto, espera a que el recuadro se dibuje y repite el proceso. Cuando termines, presiona 's'.")

    while True: # Iteración infinita para seguir buscando imágenes
        try:
            response = requests.get(base_url, headers=headers, params=params)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error al conectar con la API de Pexels: {e}")
            break

        photos = data.get('photos', [])
        if not photos:
            print("No se encontraron más imágenes. Intenta con una consulta diferente.")
            break

        for photo in photos:
            try:
                img_url = photo['src']['original']
                img_data = requests.get(img_url)
                img_data.raise_for_status()
                
                # Convierte la imagen a un array de NumPy
                image_to_annotate = np.frombuffer(img_data.content, np.uint8)
                image_to_annotate = cv2.imdecode(image_to_annotate, cv2.IMREAD_COLOR)

                if image_to_annotate is None:
                    print(f"No se pudo decodificar la imagen de la URL: {img_url}")
                    continue

                original_size = image_to_annotate.shape[:2]
                
                # Redimensiona la imagen para la visualización
                height, width = image_to_annotate.shape[:2]
                new_height = int(new_width * height / width)
                resized_image = cv2.resize(image_to_annotate, (new_width, new_height), interpolation=cv2.INTER_AREA)

                while True:
                    img_copy = resized_image.copy()
                    if start_point and end_point:
                        cv2.rectangle(img_copy, start_point, end_point, (0, 255, 0), 2)
                    
                    # Dibuja los recuadros ya anotados en la imagen
                    for annotation in annotations:
                        parts = annotation.split()
                        _, x_center, y_center, w_norm, h_norm = [float(p) for p in parts]
                        x_center_pix = int(x_center * new_width)
                        y_center_pix = int(y_center * new_height)
                        w_pix = int(w_norm * new_width)
                        h_pix = int(h_norm * new_height)
                        x1 = int(x_center_pix - w_pix / 2)
                        y1 = int(y_center_pix - h_pix / 2)
                        x2 = int(x_center_pix + w_pix / 2)
                        y2 = int(y_center_pix + h_pix / 2)
                        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    cv2.imshow("Etiquetar libro (s: guardar, n: siguiente, q: salir)", img_copy)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('s'):
                        if annotations:
                            save_annotation_file(photo['id'], annotations)
                            save_image(photo['id'], image_to_annotate)
                        else:
                            print("No se ha etiquetado ningún libro. Pasando a la siguiente imagen.")
                        reset_points()
                        annotations = []
                        break
                    elif key == ord('n'):
                        print("Pasando a la siguiente anotación en esta imagen.")
                        reset_points()
                        continue
                    elif key == ord('q'):
                        cv2.destroyAllWindows()
                        return
            except requests.exceptions.RequestException as e:
                print(f"Error al descargar la imagen de {img_url}: {e}")
            except Exception as e:
                print(f"Error inesperado al procesar la imagen: {e}")

    cv2.destroyAllWindows()
    print("Proceso de etiquetado completado.")

def save_annotation_file(photo_id, annotations_list):
    """
    Guarda las coordenadas del recuadro en el formato YOLO.
    """
    txt_filename = os.path.join(save_dir, "labels", f"{photo_id}.txt")
    with open(txt_filename, "w") as f:
        for annotation in annotations_list:
            f.write(annotation + "\n")
    
    print(f"Anotación guardada en {txt_filename}")

def save_image(photo_id, original_image):
    """
    Guarda la imagen original en la carpeta de imágenes del dataset.
    """
    img_filename = os.path.join(save_dir, "images", f"{photo_id}.jpg")
    cv2.imwrite(img_filename, original_image)
    print(f"Imagen guardada en {img_filename}")

def reset_points():
    """
    Reinicia las variables de puntos de dibujo.
    """
    global start_point, end_point, drawing
    start_point = None
    end_point = None
    drawing = False

if __name__ == "__main__":
    main()
#python src/scrapper_imagenes.py