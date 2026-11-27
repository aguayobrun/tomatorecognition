import json
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG = (128, 128)

train_gen = ImageDataGenerator(rescale=1./255, rotation_range=20,
                               zoom_range=0.2, horizontal_flip=True,
                               brightness_range=(0.7, 1.3))
val_gen = ImageDataGenerator(rescale=1./255)

train = train_gen.flow_from_directory("train", target_size=IMG,
                                      batch_size=64, class_mode="categorical")
val = val_gen.flow_from_directory("val", target_size=IMG,
                                  batch_size=64, class_mode="categorical",
                                  shuffle=False)
n_clases = len(train.class_indices)

with open("clases.json", "w") as f:
    json.dump(train.class_indices, f)

base = tf.keras.applications.MobileNetV2(
    input_shape=IMG + (3,), include_top=False, weights="imagenet")
base.trainable = False

modelo = models.Sequential([
    layers.Input(shape=IMG + (3,)),
    layers.Rescaling(2.0, offset=-1.0),   # pasa de [0,1] a [-1,1], lo que espera MobileNetV2
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(n_clases, activation="softmax"),
])

cb = [callbacks.EarlyStopping(patience=4, restore_best_weights=True),
      callbacks.ModelCheckpoint("tomate.keras", save_best_only=True)]

# Fase 1: entrenar solo la parte nueva
modelo.compile(tf.keras.optimizers.Adam(1e-3),
               "categorical_crossentropy", metrics=["accuracy"])
modelo.fit(train, validation_data=val, epochs=5, callbacks=cb)

# Fase 2: ajuste fino de las últimas capas de MobileNetV2
base.trainable = True
for capa in base.layers[:-30]:
    capa.trainable = False
modelo.compile(tf.keras.optimizers.Adam(1e-5),
               "categorical_crossentropy", metrics=["accuracy"])
modelo.fit(train, validation_data=val, epochs=5, callbacks=cb)