import cv2
import numpy as np
from tensorflow.keras.models import load_model
from src.data.preprocessing import preprocess_image

# Load surface classification model
surface_model = load_model('surface_classification_model.h5')

SURFACE_LABELS = ['deck', 'pavement', 'wall']

def predict_surface(img_path):
    img = cv2.imread(img_path)
    img = preprocess_image(img)
    img = np.expand_dims(img, axis=0)
    pred = surface_model.predict(img)[0]
    label_idx = np.argmax(pred)
    return SURFACE_LABELS[label_idx]