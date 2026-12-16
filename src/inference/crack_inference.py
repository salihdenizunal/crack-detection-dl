import cv2
import numpy as np
from tensorflow.keras.models import load_model
from src.data.preprocessing import preprocess_image

# Load crack detection model
crack_model = load_model('crack_detection_model.h5')

SURFACE_LABELS = ['deck', 'pavement', 'wall']

def predict_crack(img_path):
    img = cv2.imread(img_path)
    img = preprocess_image(img)
    img = np.expand_dims(img, axis=0)
    pred = crack_model.predict(img)[0][0]
    return 1 if pred > 0.5 else 0