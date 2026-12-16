import os
import cv2
import numpy as np
from tensorflow.keras.utils import Sequence

# Map folder names to surface and crack labels
SURFACE_MAP = {
    'D': 'deck',
    'P': 'pavement',
    'W': 'wall'
}
CRACK_MAP = {
    'CD': 1,  # Crack
    'UD': 0,  # Uncracked
    'CP': 1,
    'UP': 0,
    'CW': 1,
    'UW': 0
}

class SDNET2018Dataset(Sequence):
    def __init__(self, root_dir, img_size=(224, 224), batch_size=32, shuffle=True):
        self.root_dir = root_dir
        self.img_size = img_size
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.samples = self._gather_samples()
        self.on_epoch_end()

    def _gather_samples(self):
        samples = []
        for surface_folder in os.listdir(self.root_dir):
            surface_path = os.path.join(self.root_dir, surface_folder)
            if not os.path.isdir(surface_path):
                continue
            for crack_folder in os.listdir(surface_path):
                crack_path = os.path.join(surface_path, crack_folder)
                if not os.path.isdir(crack_path):
                    continue
                for fname in os.listdir(crack_path):
                    if fname.endswith('.jpg'):
                        img_path = os.path.join(crack_path, fname)
                        surface_label = SURFACE_MAP[surface_folder]
                        crack_label = CRACK_MAP[crack_folder]
                        samples.append((img_path, crack_label, surface_label))
        return samples

    def __len__(self):
        return int(np.ceil(len(self.samples) / self.batch_size))

    def __getitem__(self, idx):
        batch_samples = self.samples[idx * self.batch_size:(idx + 1) * self.batch_size]
        X, y_crack, y_surface = [], [], []
        for img_path, crack_label, surface_label in batch_samples:
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.img_size)
            img = img / 255.0
            X.append(img)
            y_crack.append(crack_label)
            y_surface.append(['deck', 'pavement', 'wall'].index(surface_label))
        return np.array(X), np.array(y_crack), np.array(y_surface)

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.samples)