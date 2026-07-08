import os
import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from utils import plot_history, ensure_dir


OUTPUT_DIR = "outputs/cnn"
ensure_dir(OUTPUT_DIR)


def build_small_cnn(input_shape=(32, 32, 3), num_classes=10):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(32, 3, activation='relu'),
        layers.MaxPool2D(),
        layers.Dropout(0.25),

        layers.Conv2D(64, 3, activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPool2D(),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


def prepare_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = y_train.flatten()
    y_test = y_test.flatten()

    # Split 70/15/15: take 70% of total as train, 15% val, 15% test
    total = len(x_train) + len(x_test)
    # We'll split original train into train+val (keeping original test for final eval)
    val_size = 0.15 / (1 - 0.15)  # fraction of original train to allocate to validation
    from sklearn.model_selection import train_test_split
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=val_size, stratify=y_train, random_state=42
    )

    # Normalize
    x_tr = x_tr.astype('float32') / 255.0
    x_val = x_val.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    return (x_tr, y_tr), (x_val, y_val), (x_test, y_test)


def main():
    (x_tr, y_tr), (x_val, y_val), (x_test, y_test) = prepare_data()

    model = build_small_cnn(input_shape=x_tr.shape[1:], num_classes=10)
    model.compile(
        optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy']
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(os.path.join(OUTPUT_DIR, 'cnn_best.h5'), save_best_only=True),
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
    ]

    history = model.fit(
        x_tr, y_tr,
        validation_data=(x_val, y_val),
        epochs=30,
        batch_size=64,
        callbacks=callbacks
    )

    # Evaluate
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f"Test accuracy: {test_acc:.4f}")

    # Save history plot
    plot_history(history, os.path.join(OUTPUT_DIR, 'training_history.png'))
    model.save(os.path.join(OUTPUT_DIR, 'cnn_final.h5'))


if __name__ == '__main__':
    main()
