import os
import numpy as np
import tensorflow as tf

os.environ["KERAS_BACKEND"] = "tensorflow"

tf_data = tf.data
tf_strings = tf.strings
keras = tf.keras
layers = tf.keras.layers
TextVectorization = tf.keras.layers.TextVectorization


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    try:
        keras.utils.set_random_seed(seed)
    except Exception:
        pass
