#This file was made by Google Colab

import tensorflow as tf
import cv2
import numpy as np
import matplotlib.pyplot as plt

print(tf.__version__)

from google.colab import files

uploaded = files.upload()

import zipfile

with zipfile.ZipFile("mritumer.zip", "r") as zip_ref:
    zip_ref.extractall()

import os

print(os.listdir("mritumer"))

import os

print(os.listdir("mritumer"))

import os
import cv2
import numpy as np

# Dataset path
dataset_path = "mritumer"

# Image size
IMG_SIZE = 128

images = []
labels = []

# Class names
classes = ["no", "yes"]

for label, folder in enumerate(classes):

    folder_path = os.path.join(dataset_path, folder)

    for file in os.listdir(folder_path):

        image_path = os.path.join(folder_path, file)

        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        images.append(image)
        labels.append(label)

# Convert to NumPy arrays
images = np.array(images, dtype=np.float32)
labels = np.array(labels)

print("Images Shape :", images.shape)
print("Labels Shape :", labels.shape)

from sklearn.model_selection import train_test_split

# Normalize pixel values (0-255 -> 0-1)
images = images / 255.0

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Training Images :", X_train.shape)
print("Testing Images :", X_test.shape)
print("Training Labels :", y_train.shape)
print("Testing Labels :", y_test.shape)

"""Step 3: Build the CNN Model

"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

# Create CNN Model
model = Sequential([

    # First Convolution Layer
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D(pool_size=(2,2)),

    # Second Convolution Layer
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),

    # Third Convolution Layer
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),

    # Flatten
    Flatten(),

    # Fully Connected Layer
    Dense(128, activation='relu'),

    # Dropout
    Dropout(0.5),

    # Output Layer
    Dense(1, activation='sigmoid')

])

# Compile Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Display Model Summary
model.summary()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=15,
    batch_size=32
)

loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy :", accuracy)
print("Test Loss :", loss)

import matplotlib.pyplot as plt

plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.show()

model.save("brain_tumor_cnn.keras")

from google.colab import files

files.download("brain_tumor_cnn.keras")
