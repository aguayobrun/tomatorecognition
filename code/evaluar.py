import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator

modelo = tf.keras.models.load_model("tomate.keras")
val = ImageDataGenerator(rescale=1./255).flow_from_directory(
    "val", target_size=(128, 128), batch_size=64,
    class_mode="categorical", shuffle=False)

nombres = [k.replace("Tomato___", "").replace("_", " ")
           for k, v in sorted(val.class_indices.items(), key=lambda x: x[1])]

# Precisión general
loss, acc = modelo.evaluate(val, verbose=0)
print(f"\nPrecisión en validación: {acc*100:.1f}%  (loss: {loss:.3f})\n")

# Predicciones de todo val
y_true = val.classes
y_pred = modelo.predict(val, verbose=0).argmax(axis=1)

# Reporte por clase (precision, recall, f1)
print(classification_report(y_true, y_pred, target_names=nombres, digits=3))

# Matriz de confusión
cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(10, 8))
ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(nombres)))
ax.set_yticks(range(len(nombres)))
ax.set_xticklabels(nombres, rotation=45, ha="right", fontsize=8)
ax.set_yticklabels(nombres, fontsize=8)
ax.set_xlabel("Predicción")
ax.set_ylabel("Clase real")
ax.set_title("Matriz de confusión")
for i in range(len(nombres)):
    for j in range(len(nombres)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=8)
plt.tight_layout()
plt.show()