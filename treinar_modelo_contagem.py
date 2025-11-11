import tensorflow as tf
import numpy as np


dados = np.load("dados_cnn.npz")
X_train = dados["X_train"]
y_train = dados["y_train"]
X_val = dados["X_val"]
y_val = dados["y_val"]

X_train = X_train / 255.0
X_val = X_val / 255.0

model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(128, 128, 1)),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.GlobalAveragePooling2D(), 
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1, activation='linear') 
])


model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])

model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=30, batch_size=16)

model.save("modelo_contagem_graos.h5")
print("Modelo de contagem de grãos treinado e salvo.")
