import os
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras import layers, models
from utils import plot_history, ensure_dir

OUTPUT_DIR = "outputs/transfer"
ensure_dir(OUTPUT_DIR)


IMG_SIZE = 160
BATCH_SIZE = 32


def prepare_cats_dogs_subset(num_per_class=100, img_size=IMG_SIZE):
    ds, info = tfds.load('cats_vs_dogs', split='train', with_info=True, as_supervised=True)

    cats = []
    dogs = []
    for image, label in tfds.as_numpy(ds):
        if label == 0 and len(cats) < num_per_class:
            cats.append((image, label))
        if label == 1 and len(dogs) < num_per_class:
            dogs.append((image, label))
        if len(cats) >= num_per_class and len(dogs) >= num_per_class:
            break

    data = cats + dogs

    images = [tf.image.resize(img, (img_size, img_size)).numpy() for img, _ in data]
    labels = [lbl for _, lbl in data]

    images = tf.convert_to_tensor(images, dtype=tf.float32) / 255.0
    labels = tf.convert_to_tensor(labels)

    # Shuffle and split 70/15/15
    dataset = tf.data.Dataset.from_tensor_slices((images, labels)).shuffle(1000, seed=42)
    total = len(images)
    train_count = int(0.7 * total)
    val_count = int(0.15 * total)

    ds_train = dataset.take(train_count).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    ds_rest = dataset.skip(train_count)
    ds_val = ds_rest.take(val_count).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    ds_test = ds_rest.skip(val_count).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    return ds_train, ds_val, ds_test


def build_transfer_model(num_classes=2, input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    base = tf.keras.applications.MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base.trainable = False

    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    return model, base


def main():
    ds_train, ds_val, ds_test = prepare_cats_dogs_subset(num_per_class=100)

    model, base = build_transfer_model()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(os.path.join(OUTPUT_DIR, 'transfer_best.h5'), save_best_only=True),
        tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)
    ]

    history = model.fit(ds_train, validation_data=ds_val, epochs=20, callbacks=callbacks)

    # Optionally fine-tune
    base.trainable = True
    for layer in base.layers[:-20]:
        layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    history_ft = model.fit(ds_train, validation_data=ds_val, epochs=10, callbacks=callbacks)

    # Merge histories (concatenate)
    for k in history_ft.history:
        history.history.setdefault(k, []).extend(history_ft.history[k])

    # Evaluate
    test_loss, test_acc = model.evaluate(ds_test, verbose=2)
    print(f"Transfer test accuracy: {test_acc:.4f}")

    plot_history(history, os.path.join(OUTPUT_DIR, 'transfer_history.png'))
    model.save(os.path.join(OUTPUT_DIR, 'transfer_final.h5'))


if __name__ == '__main__':
    main()
