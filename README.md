# CNN vs Transfer Learning — Image Classification

This project contains two example scripts for the assignment:

- `train_cnn.py`: A small CNN trained from scratch on CIFAR-10.
- `train_transfer.py`: Transfer learning (MobileNetV2) fine-tuned on a Cats vs Dogs subset.

Quick steps:

1. Create a Python environment and install dependencies:

```powershell
pip install -r "requirements.txt"
```

2. Run the CNN on CIFAR-10:

```powershell
python train_cnn.py
```

3. Run transfer learning (Cats vs Dogs subset):

```powershell
python train_transfer.py
```

Notes:
- CIFAR-10 is loaded from Keras datasets. The script splits train/val/test with approx 70/15/15.
- Cats vs Dogs is loaded via `tensorflow_datasets`. The script takes 100 cat and 100 dog images (200 total) to meet the assignment minimum.
- Results (models and training plots) are saved into the `outputs/` folder.
- Cite dataset sources if used in reports: CIFAR-10 (Krizhevsky), Cats vs Dogs (Kaggle / TensorFlow Datasets).

Author: Student