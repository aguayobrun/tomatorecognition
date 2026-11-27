import json
import cv2
import numpy as np
import tensorflow as tf

modelo = tf.keras.models.load_model("tomate.keras")
idx = json.load(open("clases.json"))
clases = [k for k, v in sorted(idx.items(), key=lambda x: x[1])]

def limpio(nombre):
    return nombre.replace("Tomato___", "").replace("_", " ")

UMBRAL = 0.6   # por debajo de esto muestra "No estoy seguro"

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("No se pudo abrir la cámara")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Cuadro central: la hoja debe llenar este cuadro
    h, w = frame.shape[:2]
    lado = int(min(h, w) * 0.7)
    x0, y0 = (w - lado) // 2, (h - lado) // 2
    recorte = frame[y0:y0 + lado, x0:x0 + lado]

    img = cv2.cvtColor(cv2.resize(recorte, (128, 128)), cv2.COLOR_BGR2RGB)
    x = img.astype("float32") / 255.0
    pred = modelo.predict(x[None, ...], verbose=0)[0]
    orden = pred.argsort()[::-1][:3]

    mejor = orden[0]
    if pred[mejor] >= UMBRAL:
        titulo = f"{limpio(clases[mejor])} ({pred[mejor]*100:.0f}%)"
        color = (0, 200, 0)
    else:
        titulo = "No estoy seguro"
        color = (0, 165, 255)

    cv2.rectangle(frame, (x0, y0), (x0 + lado, y0 + lado), color, 2)
    cv2.putText(frame, titulo, (x0, y0 - 12), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, color, 2)
    for n, i in enumerate(orden):
        cv2.putText(frame, f"{limpio(clases[i])}: {pred[i]*100:.0f}%",
                    (10, 25 + n * 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2)

    cv2.imshow("Hojas de tomate (q para salir)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()