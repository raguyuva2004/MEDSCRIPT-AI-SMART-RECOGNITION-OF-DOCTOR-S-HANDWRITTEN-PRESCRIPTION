import os
import pandas as pd
import numpy as np
import cv2
import pickle
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageFilter

# === CONFIGURATION ===
IMAGE_FOLDER = 'D:\\doctor_rx_recognition\\img'
EXCEL_PATH = 'D:\\doctor_rx_recognition\\example1.csv'
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50

# === STEP 1: Load and process Excel labels ===
df = pd.read_csv(EXCEL_PATH)
df['label'] = df['label'].apply(lambda x: str(x).strip())  # single label only

# === STEP 2: Label Encoder ===
lb = LabelBinarizer()
y_encoded = lb.fit_transform(df['label'])
num_classes = len(lb.classes_)

# === STEP 3: Preprocess images ===
def preprocess_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 11, 2)
    img = cv2.merge([img, img, img])  # Convert grayscale to RGB
    img = img / 255.0
    return img

X, y = [], []
for i, row in df.iterrows():
    filename = row['filename']
    if str(filename).startswith(".trashed"):
        print(f"[Skipped] Trashed file: {filename}")
        continue

    image_path = os.path.join(IMAGE_FOLDER, filename)
    if os.path.exists(image_path):
        X.append(preprocess_image(image_path))
        y.append(y_encoded[i])
    else:
        print(f"[Warning] Image not found: {image_path}")

X = np.array(X)
y = np.array(y)

print(f"Total Excel Entries: {len(df)}")
print(f"Images Successfully Loaded: {len(X)}")

# === STEP 4: Train-validation split ===
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# === STEP 5: Data Augmentation ===
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.2,
    shear_range=0.1,
    horizontal_flip=True
)
train_generator = datagen.flow(X_train, y_train, batch_size=BATCH_SIZE)

# === STEP 6: Transfer Learning Model ===
base_model = ResNet50(input_shape=(IMG_SIZE, IMG_SIZE, 3),
                      include_top=False, weights='imagenet')
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(num_classes, activation='softmax')(x)  # softmax for single-label

model = Model(inputs=base_model.input, outputs=output)

# === STEP 7: Compile and Train Top Layers ===
model.compile(optimizer=Adam(1e-4), loss='categorical_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=3, verbose=1)

model.fit(train_generator, validation_data=(X_val, y_val),
          epochs=EPOCHS, callbacks=[early_stop, reduce_lr])

# === STEP 8: Fine-tune deeper layers ===
for layer in base_model.layers[-30:]:
    layer.trainable = True

model.compile(optimizer=Adam(1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_generator, validation_data=(X_val, y_val),
          epochs=5, callbacks=[early_stop, reduce_lr])

# === STEP 9: Save Model & Label Binarizer ===
model.save("model_singlelabel.keras")
with open("label_binarizer.pkl", "wb") as f:
    pickle.dump(lb, f)
print("[INFO] Model and label binarizer saved.")

# === STEP 10: Prediction Function ===
def predict_image(image_path):
    if not os.path.exists(image_path):
        print(f"[Error] File not found: {image_path}")
        return

    img = Image.open(image_path).convert('L')
    img = img.filter(ImageFilter.MedianFilter(size=3))
    img = ImageOps.invert(img)
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    pred_index = np.argmax(preds[0])
    predicted_label = lb.classes_[pred_index]
    confidence = preds[0][pred_index]

    print(f"\nPredicted Medicine: {predicted_label} ({confidence:.4f})")

# === STEP 11: Test Prediction ===
test_image_path = 'D:\\doctor_rx_recognition\\img\\img\\IMG_20241006_153145.jpg'
predict_image(test_image_path)

# === STEP 12: Evaluation ===
print("[INFO] Generating Confusion Matrix and Classification Report...")
y_val_pred = model.predict(X_val)
y_val_pred_classes = np.argmax(y_val_pred, axis=1)
y_val_true_classes = np.argmax(y_val, axis=1)

print(classification_report(y_val_true_classes, y_val_pred_classes, target_names=lb.classes_))

cm = confusion_matrix(y_val_true_classes, y_val_pred_classes)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=lb.classes_, yticklabels=lb.classes_, cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
