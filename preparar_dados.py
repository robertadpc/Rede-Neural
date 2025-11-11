import cv2
import os
import numpy as np
from sklearn.model_selection import train_test_split

IMG_SIZE = 128
diretorio = "imagens_rotuladas"
classes = os.listdir(diretorio)

X = []
y = []

for i, classe in enumerate(classes):
    caminho = os.path.join(diretorio, classe)
    for arquivo in os.listdir(caminho):
        img_path = os.path.join(caminho, arquivo)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        X.append(img)
        y.append(i)

X = np.array(X).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
y = np.array(y)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

np.savez("dados_cnn.npz", X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
print("Dados preparados e salvos")
 