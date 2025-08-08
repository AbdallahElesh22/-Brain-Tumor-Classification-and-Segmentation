# 🧠 Brain Tumor Classification and Segmentation using GoogLeNet and U-Net

This project focuses on **automated brain tumor analysis** using deep learning. It covers two main tasks:

1. **Classification** of MRI brain images into Tumor / No Tumor using **GoogLeNet**.
2. **Segmentation** of the tumor region from MRI images using **U-Net**.

---

## 📁 Dataset

The project uses the [Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection) dataset from Kaggle.

- Classes: `yes` (tumor), `no` (no tumor)
- Image format: `.jpg`
- Image type: Grayscale or RGB

---

## 🧠 Model Architectures

### 1. Classification (GoogLeNet)
- **Input:** Preprocessed 150x150 MRI image
- **Output:** Binary classification — Tumor or No Tumor
- **Loss Function:** CrossEntropyLoss
- **Optimizer:** Adam / SGD

### 2. Segmentation (U-Net)
- **Input:** Grayscale MRI image
- **Output:** Binary mask for tumor area
- **Loss Function:** Dice Loss + BCE Loss
- **Metrics:** IoU, Dice Coefficient

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/brain-tumor-analysis.git
cd brain-tumor-analysis
pip install -r requirements.txt
````

---

## 📊 How to Train

### Classification (GoogLeNet)

```bash
python train_classifier.py
```

### Segmentation (U-Net)

```bash
python train_unet.py
```

---

## 🔍 How to Predict

### Classification Inference

```bash
python predict_classification.py --image /path/to/image.jpg
```

### Segmentation Inference

```bash
python predict_segmentation.py --image /path/to/image.jpg
```

---

## 🖼️ Sample Results

| Task           | Input Image | Output             |
| -------------- | ----------- | ------------------ |
| Classification | MRI Image   | Tumor / No Tumor   |
| Segmentation   | MRI Image   | Tumor Mask Overlay |

---

## 📦 Folder Structure

```
brain-tumor-analysis/
├── models/
│   ├── googlenet_classifier.pth
│   └── unet_segmentation.pth
├── dataset/
│   ├── yes/
│   └── no/
├── scripts/
│   ├── train_classifier.py
│   ├── train_unet.py
│   ├── predict_classification.py
│   └── predict_segmentation.py
├── utils/
│   └── metrics.py
└── README.md
```

---

## ✅ Requirements

* Python 3.8+
* PyTorch
* torchvision
* matplotlib
* numpy
* scikit-image
* OpenCV
* Pillow

```bash
pip install torch torchvision matplotlib numpy scikit-image opencv-python Pillow
```

---

## 📌 Notes

* Make sure your images are resized to `150x150` or `256x256` depending on the model.
* You can switch between CPU and GPU automatically using:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

---

## 🙌 Acknowledgements

* Dataset from [Kaggle - Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)
* Model references: GoogleNet, U-Net

---

## 📬 Contact

If you have questions, feel free to reach out:

* Email: [your.email@example.com](abdallahmohamedalhesh@gmail.com)
* GitHub: [your-username](https://github.com/AbdallahElesh22/)

---

```

---

هل ترغب أن أرسل لك أيضًا ملف `requirements.txt` جاهزًا أو سكريبتات `train_classifier.py` و `train_unet.py`؟
```
