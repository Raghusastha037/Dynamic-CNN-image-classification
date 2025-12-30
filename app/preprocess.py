from PIL import Image
import numpy as np
from config import IMG_SIZE

def preprocess_image(file):
    image = Image.open(file).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(image) / 255.0
    return arr.reshape(1, IMG_SIZE, IMG_SIZE, 3)
