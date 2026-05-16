
import os
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.utils import class_weight

DATA_DIR = 'data'
SPEC_DIR = 'spectrograms'
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15

def create_spectrogram(wav_path, spec_path):
    y, sr = librosa.load(wav_path)
    ms = librosa.feature.melspectrogram(y=y, sr=sr)
    log_ms = librosa.power_to_db(ms, ref=np.max)
    plt.figure(figsize=(2.24, 2.24), dpi=100)
    librosa.display.specshow(log_ms, sr=sr)
    plt.axis('off')
    plt.savefig(spec_path, bbox_inches='tight', pad_inches=0)
    plt.close()

def generate_spectrograms():
    for label in ['fake', 'real']:
        input_folder = os.path.join(DATA_DIR, label)
        output_folder = os.path.join(SPEC_DIR, label)
        os.makedirs(output_folder, exist_ok=True)
        for filename in os.listdir(input_folder):
            if filename.endswith('.wav'):
                wav_path = os.path.join(input_folder, filename)
                spec_path = os.path.join(output_folder, filename.replace('.wav', '.png'))
                create_spectrogram(wav_path, spec_path)

generate_spectrograms()

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_gen = datagen.flow_from_directory(
    SPEC_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    SPEC_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224, 224, 3)),
    MaxPooling2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(2, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

labels = train_gen.classes
weights = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(labels), y=labels)
cw = dict(enumerate(weights))

model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, class_weight=cw)

model.save("saved models/model.h5")
print("✅ Model trained and saved at: saved models/model.h5")
# Evaluate on validation set
val_loss, val_acc = model.evaluate(val_gen)
print(f"✅ Validation accuracy: {val_acc:.4f}")
print("Class indices:", train_gen.class_indices)


