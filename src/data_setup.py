"""
Contains functionality for creating PyTorch DataLoaders for
image classification data
"""

import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

def create_dataloaders(
        train_dir: str,
        test_dir: str,
        transforms: transforms.Compose,
        batch_size: int,
        num_workers: int = os.cpu_count()
):
    """
    Toma las rutas de los directorios de entrenamiento y prueba y los 
    convierte en Datasets y luego en DataLoaders de PyTorch.

    Args:
        train_dir: Ruta al directorio de entrenamiento.
        test_dir: Ruta al directorio de prueba.
        transform: Composicion de transformaciones de torchvision.
        batch_size: Cantidad de muestras por batch.
        num_workers: Cantidad de subprocesos para la carga de datos.

    Returns:
        Una tupla de (train_dataloader, test_dataloader, class_names)
    """

    # Crear Datasets
    train_data = datasets.ImageFolder(root=train_dir,
                                      transform=transforms,
                                      target_transform=None)
    test_data = datasets.ImageFolder(root=test_dir,
                                      transform=transforms,
                                      target_transform=None)
    
    # Extraer nombres de las clases
    class_names = train_data.classes
    
    # Crear DataLoaders
    train_dataloader = DataLoader(dataset=train_data,
                                  batch_size=batch_size,
                                  num_workers=num_workers,
                                  shuffle=True,
                                  pin_memory=True)
    test_dataloader = DataLoader(dataset=test_data,
                                  batch_size=batch_size,
                                  num_workers=num_workers,
                                  shuffle=False,
                                  pin_memory=True)
    
    return train_dataloader, test_dataloader, class_names