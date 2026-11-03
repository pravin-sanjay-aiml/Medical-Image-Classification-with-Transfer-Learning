#  Medical Image Classification with Transfer Learning

##  Project Overview

This project focuses on classifying pediatric chest X-ray images into two categories:

- **NORMAL** – Healthy chest X-ray
- **PNEUMONIA** – Chest X-ray showing pneumonia

The project uses **Transfer Learning** with pre-trained deep learning models such as ResNet50 and MobileNetV2 to identify pneumonia from chest X-ray images.

The main objective is to compare different deep learning approaches and evaluate their performance in medical image classification.

##  Dataset

**Dataset Name:** Chest X-Ray Images (Pneumonia)

**Source:** Kaggle

🔗 [Download Dataset – Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

- Total Images: 5,863
- Number of Classes: 2
- Image Type: Pediatric Chest X-ray
- Classes: NORMAL and PNEUMONIA

### Dataset Structure

```text
chest_xray/
│
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
├── test/
│   ├── NORMAL/
│   └── PNEUMONIA/
│
└── val/
    ├── NORMAL/
    └── PNEUMONIA/
```

##  Technologies Used

- Python
- Jupyter Notebook
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Pillow (PIL)
- Deep Learning
- Transfer Learning
- Convolutional Neural Networks (CNN)

##  Models Used

The following approaches are implemented and compared:

1. **Baseline Classifier** – A simple prediction baseline.
2. **CNN from Scratch** – A basic convolutional neural network.
3. **ResNet50** – Pre-trained ImageNet model used for feature extraction.
4. **MobileNetV2** – Pre-trained model used for feature extraction.
5. **MobileNetV2 Fine-Tuning** – Fine-tuning the last layers of the pre-trained model for pneumonia classification.

##  Project Workflow

1. Dataset loading and verification.
2. Data cleaning and integrity checking.
3. Exploratory Data Analysis (EDA).
4. Image preprocessing and resizing to 224 × 224.
5. Patient-grouped training and validation splitting.
6. Class imbalance handling using class weights.
7. Feature extraction using ResNet50 and MobileNetV2.
8. Transfer learning and model fine-tuning.
9. Model evaluation and comparison.
10. Grad-CAM visualization for model interpretation.
11. Saving the trained model and prediction results.

##  Model Evaluation

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall (Sensitivity)
- Specificity
- F1-Score
- ROC-AUC
- PR-AUC
- Confusion Matrix

Additional evaluation includes ROC curves, Precision-Recall curves, bootstrap confidence intervals and Grad-CAM visualizations.

### Final Model: MobileNetV2 Fine-Tuned

The final model achieved the following results on the official test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 89.4% |
| Sensitivity | 98.2% |
| Specificity | 74.8% |
| ROC-AUC | 0.960 |
| PR-AUC | 0.967 |

The evaluation uses a validation-selected classification threshold of 0.869.

##  Project Files

```text
Medical-Image-Classification/
│
├── Chest_Xray_Transfer_Learning.ipynb
├── xray_lib.py
├── README.md
│
└── work/
    ├── xray_mobilenetv2_savedmodel/
    ├── test_predictions.csv
    └── summary.json
```

*Note: The `xray_lib.py` helper module is required by the notebook. The `work/` directory contains generated model and prediction outputs after execution.*

##  How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/your-repository-name.git
```

### Step 2: Navigate to the Project Folder

```bash
cd your-repository-name
```

### Step 3: Install Required Libraries

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn pillow
```

### Step 4: Download the Dataset

Download the dataset from Kaggle and extract the `chest_xray` folder.

### Step 5: Configure Dataset Path

Set the `XRAY_DIR` environment variable to point to your extracted `chest_xray` directory, as required by the notebook.

### Step 6: Run the Jupyter Notebook

```bash
jupyter notebook
```

Open `Chest_Xray_Transfer_Learning.ipynb` and execute the notebook cells in order.

For the complete training and evaluation, set `FAST = False`.

##  Key Highlights

- Transfer learning using ImageNet-pretrained CNN architectures.
- Comparison between training from scratch and transfer learning.
- Patient-grouped data splitting to reduce data leakage.
- Class imbalance handling.
- Model fine-tuning and performance evaluation.
- Grad-CAM visualization for model interpretability.
- Model export and prediction result generation.


⭐ If you find this project useful, consider giving the repository a star!
