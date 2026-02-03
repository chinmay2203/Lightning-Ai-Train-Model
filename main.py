import os
import warnings
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau

warnings.filterwarnings('ignore')


gpu_devices = tf.config.list_physical_devices('GPU')
if gpu_devices:
    for device in gpu_devices:
        tf.config.experimental.set_memory_growth(device, True)

BASE_DIR = "dataset" 
IMG_SIZE = (96, 96)
BATCH_SIZE = 32

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(BASE_DIR, "train"),
    labels="inferred",
    label_mode="binary",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    os.path.join(BASE_DIR, "valid"),
    labels="inferred",
    label_mode="binary",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


class_names = train_dataset.class_names
print(f"Detected Classes: {class_names}")

train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(buffer_size=AUTOTUNE)


data_augmentation = Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.1),
])


model = models.Sequential([
    layers.Input(shape=(96, 96, 3)),
    data_augmentation,
    layers.Rescaling(1./255),
    
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(), 
    layers.MaxPooling2D(),
    
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(),
    
    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5), 
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


class_weight = {0: 5.0, 1: 1.0} 

checkpoint_cb = ModelCheckpoint("face_model.h5", save_best_only=True, monitor='val_loss')
lr_reducer = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=10, min_lr=1e-7, verbose=1)


print("🚀 Training starting for FULL 300 epochs...")
history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=300,
    class_weight=class_weight,
    callbacks=[checkpoint_cb, lr_reducer] 
)