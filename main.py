import os
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from keras.models import Model
from keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.utils import to_categorical
from sklearn.datasets import fetch_lfw_people
from collections import Counter

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("📂 Loading LFW dataset...")

# === STEP 1: Load dataset ===
lfw = fetch_lfw_people(min_faces_per_person=30, resize=0.5, color=True)
X = lfw.images
y = lfw.target
target_names = lfw.target_names

print(f"✅ Raw dataset loaded: {len(X)} images, {len(target_names)} classes")

# === STEP 2: Filter top 15 classes ===
count = Counter(y)
top_classes = [cls for cls, _ in count.most_common(15)]
mask = np.isin(y, top_classes)
X, y = X[mask], y[mask]
print(f"✅ Filtered dataset: {len(X)} images, {len(top_classes)} classes")

# === STEP 3: Process images one-by-one (low memory) ===
processed_images = []
for img in X:
    img = tf.image.convert_image_dtype(img, tf.float32)
    if img.shape[-1] == 1:
        img = tf.image.grayscale_to_rgb(img)
    img = tf.image.resize(img, (96, 96))
    processed_images.append(img.numpy())
X = np.stack(processed_images)
print(f"✅ Preprocessed images: {X.shape}")

# === STEP 4: Encode labels ===
encoder = LabelEncoder()
y_enc = encoder.fit_transform(y)
y_cat = to_categorical(y_enc, num_classes=len(np.unique(y_enc)))

# === STEP 5: Train-test split ===
X_train, X_test, y_train, y_test = train_test_split(X, y_cat, test_size=0.2, stratify=y_cat, random_state=42)
print(f"✅ Train/Test Split: {X_train.shape[0]} train, {X_test.shape[0]} test")

# === STEP 6: Data Augmentation ===
train_aug = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest",
    rescale=1./255
)

test_aug = ImageDataGenerator(rescale=1./255)

# === STEP 7: Model (Transfer Learning with MobileNetV2) ===
print("🧠 Building MobileNetV2 model...")
base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=Input(shape=(96, 96, 3)))
base_model.trainable = False  # freeze base layers

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
output = Dense(len(np.unique(y_enc)), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer=Adam(learning_rate=1e-4),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# === STEP 8: Callbacks ===
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=3, verbose=1)
]

# === STEP 9: Train top layers ===
print("🚀 Training top layers...")
history = model.fit(
    train_aug.flow(X_train, y_train, batch_size=32),
    validation_data=test_aug.flow(X_test, y_test),
    epochs=15,
    callbacks=callbacks,
    verbose=2
)

# === STEP 10: Fine-tune deeper layers ===
print("🔧 Fine-tuning MobileNetV2 last 30 layers...")
for layer in base_model.layers[-30:]:
    layer.trainable = True

model.compile(optimizer=Adam(learning_rate=1e-5),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

fine_tune_history = model.fit(
    train_aug.flow(X_train, y_train, batch_size=32),
    validation_data=test_aug.flow(X_test, y_test),
    epochs=10,
    callbacks=callbacks,
    verbose=2
)

# === STEP 11: Evaluate ===
loss, acc = model.evaluate(test_aug.flow(X_test, y_test))
print(f"🎯 Final Test Accuracy: {acc * 100:.2f}%")

# === STEP 12: Save results ===
os.makedirs("results", exist_ok=True)
model.save("results/lfw_mobilenetv2_finetuned.h5")
print("💾 Model saved to results/lfw_mobilenetv2_finetuned.h5")

# === STEP 13: Plot accuracy curve ===
plt.figure(figsize=(10,5))
plt.plot(history.history['accuracy'] + fine_tune_history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'] + fine_tune_history.history['val_accuracy'], label='Val Acc')
plt.title("Training Accuracy Progress")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("results/training_accuracy_curve.png")
plt.show()

print("✅ Training complete! 🎉 Ready for GitHub, LinkedIn, or Streamlit deployment.")
