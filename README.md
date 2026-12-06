# Arabic Handwritten Characters CNN

CNN classifier for the Arabic Handwritten Characters Dataset (AHCD, Kaggle `mloey1/ahcd1`).

- Data: 16,800 grayscale 32x32 images, 28 letters. Official split: 13,440 train / 3,360 test (480 / 120 per letter).
- Model: 3-block VGG-style CNN, 291k parameters, BatchNorm, light affine augmentation, AdamW + OneCycle, 30 epochs.
- **Test accuracy: 98.57%** (3,312 / 3,360), macro-F1 0.9857. Final epoch gives the same number.
- Most confused: zain->reh, zah->tah, dad->sad, thal->dal/zain (letters that differ by a dot or small stroke).
- Caveat: the dataset has no writer IDs, so the split is not proven writer-independent.

Files: `AHCD_cnn_classifier.ipynb` (run in Colab), `train_ahcd.py`, `ahcd_cnn_best.pt` (PyTorch weights), `confusion_matrix.png`, `results_summary.json`, `WRITEUP.md`.

Run: `pip install kagglehub torch torchvision`, then `python train_ahcd.py --root <dataset folder> --epochs 30`.
The dataset is not included; the notebook downloads it with kagglehub.
