import tensorflow as tf
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from app.create_model import build_model
from config import IMG_SIZE, BATCH_SIZE, EPOCHS

# ✅ OPTIMIZER FACTORIES (CRITICAL FIX)
OPTIMIZERS = {
    "adam": lambda: tf.keras.optimizers.Adam(),
    "sgd": lambda: tf.keras.optimizers.SGD(0.01, momentum=0.9),
    "rmsprop": lambda: tf.keras.optimizers.RMSprop(),
    "adagrad": lambda: tf.keras.optimizers.Adagrad(),
    "adamax": lambda: tf.keras.optimizers.Adamax(),
    "nadam": lambda: tf.keras.optimizers.Nadam()
}

def train_with_all_optimizers(model_name: str, dataset_path: str):
    best_acc = 0.0
    best_model = None
    best_optimizer = None

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    train = datagen.flow_from_directory(
        dataset_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training"
    )

    val = datagen.flow_from_directory(
        dataset_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation"
    )

    for opt_name, opt_fn in OPTIMIZERS.items():
        print(f"🚀 Training {model_name} with {opt_name}")

        model = build_model(model_name)
        optimizer = opt_fn()  # ✅ NEW optimizer instance

        model.compile(
            optimizer=optimizer,
            loss="binary_crossentropy",
            metrics=["accuracy"]
        )

        history = model.fit(
            train,
            validation_data=val,
            epochs=EPOCHS,
            verbose=0
        )

        val_acc = max(history.history["val_accuracy"])

        print(f"✅ {opt_name} → val_accuracy: {val_acc}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_model = model
            best_optimizer = opt_name

    os.makedirs("saved_models", exist_ok=True)
    model_path = f"saved_models/{model_name}_{best_optimizer}.h5"
    best_model.save(model_path)

    return {
        "best_model": model_name,
        "best_optimizer": best_optimizer,
        "best_accuracy": round(best_acc, 4),
        "model_path": model_path
    }
