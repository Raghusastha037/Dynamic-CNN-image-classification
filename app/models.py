import tensorflow as tf

_loaded_models = {}

def load_model(path):
    if path not in _loaded_models:
        _loaded_models[path] = tf.keras.models.load_model(path)
    return _loaded_models[path]
