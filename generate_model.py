import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Input
import numpy as np
import os

# Dummy data with correct shape: (100 samples of 224x224x3)
x_train = np.random.rand(100, 224, 224, 3)
y_train = np.random.randint(0, 2, size=(100,))

# Create a simple model to match spectrogram input size
model = Sequential([
    Input(shape=(224, 224, 3)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train once to initialize weights
model.fit(x_train, y_train, epochs=1)

# Make sure folder exists
os.makedirs("saved models", exist_ok=True)

# Save model
model.save("saved models/model.h5")
print("✅ Model saved at: saved models/model.h5")
