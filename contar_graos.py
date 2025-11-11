import tensorflow as tf
import cv2
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt

model = tf.keras.models.load_model("modelo_granulometria.h5")
CLASSES = ["fina", "media", "grossa"]
IMG_SIZE = 128
PASTA = "testes"

def analisar_e_contar(caminho, exibir=False):
    img_original = cv2.imread(caminho)
    if img_original is None:
        print(f"⚠️ Erro ao ler: {caminho}")
        return None

    escala = 0.5
    img = cv2.resize(img_original, (0,0), fx=escala, fy=escala)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if np.mean(thresh) > 127:
        thresh = cv2.bitwise_not(thresh)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    contagem = {"fina": 0, "media": 0, "grossa": 0}
    total_graos = 0
    img_saida = img.copy()

    for i, c in enumerate(contornos, 1):
        area = cv2.contourArea(c)
        if area < 25:  
            continue

        x, y, w, h = cv2.boundingRect(c)
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        roi = roi.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0

        pred = model.predict(roi, verbose=0)
        classe = CLASSES[np.argmax(pred)]
        contagem[classe] += 1

        total_graos += 1

        cv2.rectangle(img_saida, (x, y), (x+w, y+h), (0, 255, 0), 1)
        cv2.putText(img_saida, str(total_graos), (x, y-3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)

    if total_graos == 0:
        return {"imagem": os.path.basename(caminho), "total": 0, "fina": 0, "media": 0, "grossa": 0}

    porcentagens = {k: (v / total_graos) * 100 for k, v in contagem.items()}

    if exibir:
        plt.figure(figsize=(8,6))
        plt.imshow(cv2.cvtColor(img_saida, cv2.COLOR_BGR2GRAY), cmap='gray')
        plt.title(f"{os.path.basename(caminho)} — Total: {total_graos} grãos")
        plt.axis("off")
        plt.show()

    print(f"\n📸 {os.path.basename(caminho)}:")
    print(f"   Total de grãos: {total_graos}")
    for tipo, qtd in contagem.items():
        print(f"   {tipo}: {qtd} ({porcentagens[tipo]:.2f}%)")

    return {
        "imagem": os.path.basename(caminho),
        "total": total_graos,
        **contagem,
        **{f"%_{k}": f"{v:.2f}%" for k, v in porcentagens.items()}
    }

resultados = []
for arquivo in os.listdir(PASTA):
    if arquivo.lower().endswith((".jpg", ".jpeg", ".png")):
        caminho = os.path.join(PASTA, arquivo)
        resultado = analisar_e_contar(caminho, exibir=True)  # mostra imagem
        if resultado:
            resultados.append(resultado)

if resultados:
    df = pd.DataFrame(resultados)
    df.to_csv("contagem_graos.csv", index=False, encoding="utf-8")
    print("\n📊 Resultados salvos em 'contagem_graos.csv'")
else:
    print("⚠️ Nenhuma imagem processada.")
