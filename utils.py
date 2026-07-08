import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def plot_history(history, out_path):
    ensure_dir(os.path.dirname(out_path) or "./")
    acc = history.history.get('accuracy') or history.history.get('acc')
    val_acc = history.history.get('val_accuracy') or history.history.get('val_acc')
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    epochs = range(1, len(loss) + 1)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, 'bo-', label='train_loss')
    plt.plot(epochs, val_loss, 'ro-', label='val_loss')
    plt.title('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    if acc:
        plt.plot(epochs, acc, 'bo-', label='train_acc')
    if val_acc:
        plt.plot(epochs, val_acc, 'ro-', label='val_acc')
    plt.title('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def cifar_splits(x_train, y_train, x_test, test_size_val=0.15):
    # x_train originally 50000, x_test 10000
    # We'll split original train into train+val, and keep test as provided
    val_size = test_size_val / (1 - test_size_val)
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=val_size, stratify=y_train, random_state=42
    )
    return (x_tr, y_tr), (x_val, y_val), (x_test, y_train[:len(x_test)])
