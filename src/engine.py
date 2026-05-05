import torch
import copy
from tqdm.auto import tqdm
from typing import Dict, List, Tuple

class ModelTrainer:
    """
    Motor de entrenamiento para modelos PyTorch.
    Maneja el estado interno, el bucle de entrenamiento, el cálculo exacto de métricas
    y el guardado automático de los mejores pesos (Checkpointing).
    """

    def __init__(self, 
                 model: torch.nn.Module,
                 train_dataloader: torch.utils.data.DataLoader,
                 test_dataloader: torch.utils.data.DataLoader,
                 optimizer: torch.optim.Optimizer,
                 loss_fn: torch.nn.Module,
                 device: torch.device):
        
        # Mantenimiento de estado
        self.model = model.to(device)
        self.train_dataloader = train_dataloader
        self.test_dataloader = test_dataloader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        
        # Diccionario para almacenar el historial de métricas
        self.history: Dict[str, List[float]] = {
            "train_loss": [], "train_acc": [], 
            "test_loss": [], "test_acc": []
        }
        
        # Atributos para checkpointing
        self.best_test_loss = float('inf')
        self.best_model_weights = copy.deepcopy(self.model.state_dict())

    def _train_step(self) -> Tuple[float, float]:
        """Método privado: Ejecuta una época completa de entrenamiento."""
        self.model.train()
        
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0

        for X, y in self.train_dataloader:
            X, y = X.to(self.device), y.to(self.device)

            # 1. Forward pass
            y_pred = self.model(X)
            loss = self.loss_fn(y_pred, y)

            # 2. Backward pass y optimización
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 3. Cálculo de métricas exactas
            # Multiplicamos la pérdida por el tamaño del batch para obtener la suma real
            running_loss += loss.item() * X.size(0)
            
            y_pred_class = torch.argmax(y_pred, dim=1) # No es necesario aplicar softmax para argmax
            running_corrects += torch.sum(y_pred_class == y).item()
            
            total_samples += X.size(0)

        # Promedios ponderados exactos
        epoch_loss = running_loss / total_samples
        epoch_acc = running_corrects / total_samples
        
        return epoch_loss, epoch_acc

    def _test_step(self) -> Tuple[float, float]:
        """Método privado: Ejecuta una época completa de evaluación."""
        self.model.eval()
        
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0

        with torch.inference_mode():
            for X, y in self.test_dataloader:
                X, y = X.to(self.device), y.to(self.device)

                y_pred_logits = self.model(X)
                loss = self.loss_fn(y_pred_logits, y)

                running_loss += loss.item() * X.size(0)
                y_pred_labels = y_pred_logits.argmax(dim=1)
                running_corrects += torch.sum(y_pred_labels == y).item()
                total_samples += X.size(0)

        epoch_loss = running_loss / total_samples
        epoch_acc = running_corrects / total_samples
        
        return epoch_loss, epoch_acc

    def fit(self, epochs: int) -> Dict[str, List[float]]:
        """
        Método público principal: Orquesta el entrenamiento durante múltiples épocas.
        Implementa checkpointing en memoria para retener la mejor versión del modelo.
        """
        print(f"Entrenando en el dispositivo: {self.device}")
        
        for epoch in tqdm(range(epochs), desc="Progreso General"):
            
            # Ejecutar pasos
            train_loss, train_acc = self._train_step()
            test_loss, test_acc = self._test_step()

            # Imprimir resultados
            print(
                f"Época {epoch+1}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f}"
            )

            # Actualizar historial
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["test_loss"].append(test_loss)
            self.history["test_acc"].append(test_acc)

            # Checkpointing: Guardar los pesos si la pérdida de prueba mejora
            if test_loss < self.best_test_loss:
                self.best_test_loss = test_loss
                # Guardar una copia profunda para no mantener una referencia mutante
                self.best_model_weights = copy.deepcopy(self.model.state_dict())
                print(f"  -> ¡Nuevo mejor modelo encontrado! Test Loss mejorada a {test_loss:.4f}")

        # Finalizado el bucle, restaurar los mejores pesos encontrados
        print(f"\nEntrenamiento completado. Restaurando pesos con Test Loss: {self.best_test_loss:.4f}")
        self.model.load_state_dict(self.best_model_weights)
        
        return self.history