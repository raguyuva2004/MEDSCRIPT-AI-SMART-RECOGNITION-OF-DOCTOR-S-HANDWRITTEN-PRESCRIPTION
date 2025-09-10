import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, Sequential, Model
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import os

# Parameters
IMG_HEIGHT, IMG_WIDTH = 224, 224  # MobileNetV2 input size
BATCH_SIZE = 32
EPOCHS_INITIAL = 10
EPOCHS_FINE_TUNE = 10

# Load Excel file with image names and labels
excel_path = 'D:\\doctor_rx_recognition\\example1.csv'
df = pd.read_csv(excel_path)

# Image folder path
image_folder = 'D:\\doctor_rx_recognition\\img'

# Adaptive Thresholding function
def adaptive_threshold_preprocess(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found or unable to read: {img_path}")
    img = cv2.medianBlur(img, 3)
    thresh = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    img_resized = cv2.resize(thresh, (IMG_WIDTH, IMG_HEIGHT))
    img_3ch = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
    return img_3ch.astype(np.float32) / 255.0  # float32 to save memory

# Generator for batch loading
def data_generator(image_paths, labels, batch_size):
    while True:
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i+batch_size]
            batch_labels = labels[i:i+batch_size]
            batch_images = []
            for path in batch_paths:
                batch_images.append(adaptive_threshold_preprocess(path))
            yield np.array(batch_images, dtype=np.float32), np.array(batch_labels)

# Prepare image paths and labels (no full loading here)
image_paths = []
labels = []

for _, row in df.iterrows():
    filename = str(row['filename']).strip()
    if filename.startswith(".trashed"):
        print(f"[Skipped] Trashed file: {filename}")
        continue

    img_path = os.path.join(image_folder, filename)
    if not os.path.exists(img_path):
        print(f"[Warning] Image file does not exist, skipping: {img_path}")
        continue

    image_paths.append(img_path)
    labels.append(row['label'])

labels = np.array(labels)
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)
num_classes = len(label_encoder.classes_)

# Train/test split
train_paths, test_paths, y_train, y_test = train_test_split(
    image_paths, labels_encoded, test_size=0.2, random_state=42
)

# Data augmentation
data_augmentation = Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(height_factor=(-0.15, -0.05), width_factor=(-0.15, -0.05)),
])

# Load MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Build model
inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax')(x)
model = Model(inputs, outputs)

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

model.summary()

# Training with generator
train_steps = len(train_paths) // BATCH_SIZE
val_steps = len(test_paths) // BATCH_SIZE

train_gen = data_generator(train_paths, y_train, BATCH_SIZE)
val_gen = data_generator(test_paths, y_test, BATCH_SIZE)

history = model.fit(
    train_gen,
    steps_per_epoch=train_steps,
    validation_data=val_gen,
    validation_steps=val_steps,
    epochs=EPOCHS_INITIAL
)

# Fine-tuning
base_model.trainable = True
fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

total_epochs = EPOCHS_INITIAL + EPOCHS_FINE_TUNE
history_fine = model.fit(
    train_gen,
    steps_per_epoch=train_steps,
    validation_data=val_gen,
    validation_steps=val_steps,
    epochs=total_epochs,
    initial_epoch=history.epoch[-1]
)

# Evaluation
loss, accuracy = model.evaluate(val_gen, steps=val_steps)
print(f"Test accuracy after fine-tuning: {accuracy * 100:.2f}%")

# Prediction
def predict_medicine(img_path):
    img = adaptive_threshold_preprocess(img_path)
    img = np.expand_dims(img, axis=0)
    preds = model.predict(img)
    pred_class = np.argmax(preds, axis=1)[0]
    medicine_name = label_encoder.inverse_transform([pred_class])[0]
    print("Prediction probabilities:")
    for i, prob in enumerate(preds[0]):
        print(f"{label_encoder.classes_[i]}: {prob:.4f}")
    print(f"Predicted medicine: {medicine_name}")
    return medicine_name

# Example
predict_medicine('D:\\doctor_rx_recognition\\img\\img\\IMG_20241006_143544 - Copy.jpg')  #tab glimestar 1
