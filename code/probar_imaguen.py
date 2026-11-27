import sys, json, random, glob, os
import matplotlib.pyplot as plt
import tensorflow as tf

modelo = tf.keras.models.load_model("tomate.keras")
idx = json.load(open("clases.json"))
clases = [k for k, v in sorted(idx.items(), key=lambda x: x[1])]

if len(sys.argv) > 1:
    ruta = sys.argv[1]
    real = None
else:
    ruta = random.choice(glob.glob("val/*/*.*"))
    real = os.path.basename(os.path.dirname(ruta))

img = tf.keras.utils.load_img(ruta, target_size=(128, 128))
x = tf.keras.utils.img_to_array(img) / 255.0
pred = modelo.predict(x[None, ...], verbose=0)[0]

def limpio(nombre):
    return nombre.replace("Tomato___", "").replace("_", " ")

orden = pred.argsort()[::-1]
filas = [[limpio(clases[i]), f"{pred[i]*100:.1f}%"] for i in orden]

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1.5]})

# Imagen (se muestra a su tamaño original, no a 128x128)
ax1.imshow(tf.keras.utils.load_img(ruta))
ax1.axis("off")
ax1.set_title("Real: " + limpio(real) if real else "Imagen elegida")

# Tabla
ax2.axis("off")
tabla = ax2.table(cellText=filas, colLabels=["Clase", "Probabilidad"],
                  loc="center", cellLoc="left", colWidths=[0.75, 0.25])
tabla.auto_set_font_size(False)
tabla.set_fontsize(10)
tabla.scale(1, 1.7)

# Colores: azul = predicción, verde = clase real
for fila, i in enumerate(orden, start=1):
    if fila == 1:
        for col in range(2):
            tabla[fila, col].set_facecolor("#cfe3ff")
    if clases[i] == real:
        for col in range(2):
            tabla[fila, col].set_facecolor("#c8f0c8")

ax2.set_title("Predicción: " + limpio(clases[orden[0]]))
plt.tight_layout()
plt.show()