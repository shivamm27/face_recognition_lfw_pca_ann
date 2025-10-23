from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from sklearn.model_selection import train_test_split
import numpy as np

def train_cnn(X, y, num_classes, epochs=20):
    # Reshape input: (samples, height, width, 1)
    X = X.reshape(-1, 50, 37, 1)  # 50x37 from LFW PCA size assumption
    X = X / 255.0  # normalize pixel values

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(50, 37, 1)),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer=Adam(learning_rate=0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=32,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"\n✅ CNN Test Accuracy: {test_acc * 100:.2f}%")

    return model, history
