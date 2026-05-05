import shutil
from pathlib import Path
from torch.utils.data import random_split

class DataManager:
    """Gestiona la estructura física de los archivos de imagen para MLOps."""
    def __init__(self, base_data_path: str):
        self.base_path = Path(base_data_path)
        self.raw_path = self.base_path / "raw"
        self.processed_path = self.base_path / "processed"
        self.train_path = self.processed_path / "train"
        self.test_path = self.processed_path / "test"

    def prepare_data(self, source_dirs: list, train_ratio: float = 0.8):
        """Unifica las fuentes raw y las divide directamente en processed (train/test)."""
        if self.processed_path.exists():
            shutil.rmtree(self.processed_path)
        
        self.train_path.mkdir(parents=True, exist_ok=True)
        self.test_path.mkdir(parents=True, exist_ok=True)

        for source in source_dirs:
            source_path = self.raw_path / source
            if not source_path.exists(): continue

            classes = [d for d in source_path.iterdir() if d.is_dir()]
            
            for class_dir in classes:
                images = list(class_dir.glob("*.jpg"))
                if not images: continue

                train_size = int(len(images) * train_ratio)
                test_size = len(images) - train_size
                train_imgs, test_imgs = random_split(images, [train_size, test_size])

                self._copy_files(train_imgs, self.train_path / class_dir.name, source)
                self._copy_files(test_imgs, self.test_path / class_dir.name, source)

    def _copy_files(self, file_paths, target_dir, prefix):
        target_dir.mkdir(parents=True, exist_ok=True)
        for img_path in file_paths:
            # Añadir prefijo para evitar que fotos custom sobrescriban las de internet
            shutil.copy2(img_path, target_dir / f"{prefix}_{img_path.name}")