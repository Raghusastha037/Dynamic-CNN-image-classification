from fastapi import APIRouter, UploadFile, File
from app.preprocess import preprocess_image
from app.models import load_model
from app.train_model import train_with_all_optimizers

router = APIRouter()

@router.post("/train")
def train(dataset_path: str, model_name: str):
    return train_with_all_optimizers(model_name, dataset_path)

@router.post("/predict")
def predict(model_path: str, file: UploadFile = File(...)):
    model = load_model(model_path)
    image = preprocess_image(file.file)

    prob = model.predict(image)[0][0]
    return {
        "prediction": "Dog" if prob > 0.5 else "Cat",
        "confidence": round(float(prob), 4)
    }
