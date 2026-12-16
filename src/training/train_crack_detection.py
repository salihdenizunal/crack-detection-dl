pip install tensorflow opencv-python matplotlib
import os
from src.data.dataset_loader import SDNET2018Dataset
from src.models.crack_detection_model import build_crack_detection_model
from src.data.preprocessing import get_augmentation
from sklearn.model_selection import train_test_split
import numpy as np

# Set paths
DATASET_PATH = os.path.join('..', '..', 'SDNET2018')
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

# Load dataset
full_dataset = SDNET2018Dataset(DATASET_PATH, img_size=IMG_SIZE, batch_size=1, shuffle=True)
X, y_crack, _ = [], [], []
for i in range(len(full_dataset)):
    imgs, cracks, _ = full_dataset[i]
    X.extend(imgs)
    y_crack.extend(cracks)
X = np.array(X)
y_crack = np.array(y_crack)

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(X, y_crack, test_size=0.2, random_state=42, stratify=y_crack)

# Data augmentation
aug = get_augmentation()
train_gen = aug.flow(X_train, y_train, batch_size=BATCH_SIZE)
val_gen = aug.flow(X_val, y_val, batch_size=BATCH_SIZE)

# Build and train model
model = build_crack_detection_model(input_shape=IMG_SIZE + (3,))
history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

# Save model
model.save('crack_detection_model.h5')