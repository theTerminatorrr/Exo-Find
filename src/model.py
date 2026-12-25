import keras
import numpy as np
from keras import layers

LOWER_CLIP = -20.0  # very deep dips are capped so they do not dominate training


def prepare(X):
    """Turn preprocessed flux (stars, time) into CNN input (stars, time, 1)."""
    return (np.clip(X, LOWER_CLIP, None) / 5.0).astype("float32")[..., None]


def build_model(length=3197):
    inputs = keras.Input(shape=(length, 1))
    x = inputs
    for filters, size in [(8, 11), (16, 11), (32, 7)]:
        x = layers.Conv1D(filters, size, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(4)(x)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.Concatenate()(
        [layers.GlobalMaxPooling1D()(x), layers.GlobalAveragePooling1D()(x)]
    )
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return model
