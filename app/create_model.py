from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.applications import VGG16, VGG19, ResNet50, DenseNet121
from config import IMG_SIZE

def build_model(name: str):
    if name == "cnn":
        return Sequential([
            Conv2D(32, (3,3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
            MaxPooling2D(),
            Conv2D(64, (3,3), activation="relu"),
            MaxPooling2D(),
            Flatten(),
            Dense(128, activation="relu"),
            Dense(1, activation="sigmoid")
        ])

    if name == "alexnet":
        return Sequential([
            Conv2D(96, (11,11), strides=4, activation="relu",
                   input_shape=(IMG_SIZE, IMG_SIZE, 3)),
            MaxPooling2D(pool_size=3, strides=2),
            Conv2D(256, (5,5), activation="relu"),
            MaxPooling2D(pool_size=3, strides=2),
            Flatten(),
            Dense(4096, activation="relu"),
            Dropout(0.5),
            Dense(1, activation="sigmoid")
        ])

    base_models = {
        "vgg16": VGG16,
        "vgg19": VGG19,
        "resnet50": ResNet50,
        "densenet121": DenseNet121
    }

    base = base_models[name](
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base.trainable = False

    return Sequential([
        base,
        Flatten(),
        Dense(128, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
