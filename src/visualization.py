import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

class Visualizer:
    """
    Clase dedicada a la visualización y análisis gráfico de imágenes 
    dentro del pipeline de MLOps y Computer Vision.
    """
    def __init__(self, seed: int = 42):
        """
        Inicializa el visualizador. Permite fijar una semilla para reproducibilidad.
        """
        self.seed = seed
        if self.seed is not None:
            random.seed(self.seed)

    def plot_random_image(self, image_paths: list):
        """
        Selecciona una imagen aleatoria de una lista de rutas y la plotea con sus dimensiones.
        """
        if not image_paths:
            print("Error: La lista de imágenes está vacía.")
            return

        # Elegir imagen aleatoria
        random_image_path = random.choice(image_paths)
        image_class = random_image_path.parent.stem
        
        # Obtener y convertir la imagen
        with Image.open(random_image_path) as img:
            # Convertir la imagen a array
            img_as_array = np.asarray(img)

            # Ploteo
            plt.figure(figsize=(10, 7))
            plt.imshow(img_as_array)
            plt.title(f"Clase: {image_class} | Dimensiones: {img_as_array.shape} -> [Alto, Ancho, Canales]")
            plt.axis('off')
            plt.show()

    def plot_transformed_images(self, image_paths: list, transform, n: int = 3):
        """
        Selecciona 'n' imágenes aleatorias y plotea la versión original frente a la transformada.
        """
        if not image_paths:
            print("Error: La lista de imágenes está vacía.")
            return

        # Asegurar que no intentamos extraer más imágenes de las que hay
        k_samples = min(n, len(image_paths))
        random_image_paths = random.sample(image_paths, k=k_samples)
        
        for image_path in random_image_paths:
            with Image.open(image_path) as f:
                fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(12, 5))
                
                # Plot Imagen Original
                ax[0].imshow(f)
                ax[0].set_title(f"Original\nTamaño: {f.size}")
                ax[0].axis("off")

                # Transformar la imagen
                transformed_image = transform(f)
                
                # Ajuste de dimensiones para Matplotlib: [Canales, Alto, Ancho] -> [Alto, Ancho, Canales]
                if hasattr(transformed_image, 'permute'):
                    transformed_image = transformed_image.permute(1, 2, 0).numpy()
                
                # Prevenir advertencias de Matplotlib recortando valores al rango válido
                if isinstance(transformed_image, np.ndarray):
                    transformed_image = np.clip(transformed_image, 0, 1)

                # Plot Imagen Transformada
                ax[1].imshow(transformed_image)
                ax[1].set_title(f"Transformada\nDimensiones: {transformed_image.shape}")
                ax[1].axis("off")

                fig.suptitle(f"Clase: {image_path.parent.stem}", fontsize=16)
                plt.tight_layout()
                plt.show()