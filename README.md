# 🧠 Brain Tumor Classification_Segmentation Desktop App

**Developed by Rana Elmaghraby**
# Demo 
https://drive.google.com/file/d/1NIrnZjb-QISj_idIET3HcmfUo5WeTan4/view?usp=sharing

An AI-powered desktop application for brain MRI analysis, integrating Deep Learning classification, tumor segmentation, experiment tracking with MLflow, patient data management using SQLite, and automated PDF report generation.
<img width="1917" height="1015" alt="Screenshot 2026-12-14 003017" src="https://github.com/user-attachments/assets/98f40ce7-1d9a-42b0-8e12-a0bfa3856ed0" />
<img width="1917" height="1018" alt="Screenshot 2026-12-14 003028" src="https://github.com/user-attachments/assets/62ce9155-d1a1-4d63-906f-8be4b138a175" />

---

## 🌸 Project Overview

This project aims to develop an integrated AI-based system for brain MRI analysis.

It combines multiple Deep Learning models with a desktop application that allows users to upload MRI images, enter patient information, perform automated tumor classification and segmentation, and generate detailed PDF reports.

The project also incorporates MLflow for experiment tracking and model performance comparison, providing a structured workflow for managing and evaluating machine learning experiments.

### Key Features

- **Brain Tumor Classification:** Classifies MRI images into four categories: Glioma, Meningioma, No Tumor, and Pituitary.
- **Brain Tumor Segmentation:** Uses a U-Net-based model to identify and visualize tumor regions.
- **Deep Learning Experiments:** Evaluates seven different classification experiments using custom CNN architectures and Transfer Learning.
- **MLflow Integration:** Tracks experiments, parameters, metrics, and model performance.
- **Grad-CAM Visualization:** Highlights image regions that contribute to classification predictions.
- **Desktop Application:** Provides an interface for uploading MRI images and entering patient information.
- **Patient Management:** Stores patient information and examination records using SQLite.
- **Automated PDF Reports:** Generates downloadable examination reports containing patient information, predictions, and analysis results.

---

## 🧠 Deep Learning Models

### 1. Classification

Seven experiments were conducted to investigate the impact of different optimizers, learning rates, CNN architectures, and transfer learning strategies.

| Experiment | Model | Main Configuration | Test Accuracy |
|---|---|---|---:|
| EX1 | Custom CNN 1 | SGD, LR = 0.001 | 80.19% |
| EX2 | Custom CNN 2 | SGD, LR = 0.001 | 77.94% |
| EX3 | Custom CNN 3 | Adam, LR = 0.001 | 92.31% |
| EX4 | Custom CNN 4 | Adam, LR = 0.0007 | 93.56% |
| EX5 | Custom CNN 5 | Batch Normalization, Max + Average Pooling | 88.31% |
| EX6 | EfficientNet-B0 | Transfer Learning – Frozen Backbone | 82.44% |
| EX7 | EfficientNet-B0 | Fine-Tuning | **95.38%** |

### Overall Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| CNN 1 | 80.19% | 81.80% | 80.19% | 79.15% |
| CNN 2 | 77.94% | 78.07% | 77.94% | 76.88% |
| CNN 3 | 92.31% | 92.94% | 92.31% | 92.06% |
| CNN 4 | 93.56% | 94.00% | 93.56% | 93.40% |
| CNN 5 | 88.31% | 89.53% | 88.31% | 88.00% |
| **EfficientNet-B0 (Fine-Tuned)** | **95.38%** | **95.64%** | **95.38%** | **95.28%** |

*Precision, Recall, and F1-Score are calculated using macro averaging.*

**Best Performing Model:** EfficientNet-B0 with Fine-Tuning (EX7), achieving 95.38% test accuracy.

### 2. Segmentation

A U-Net-based Deep Learning model is integrated to identify tumor regions in MRI images.

The segmentation component provides:

- Predicted tumor masks.
- Tumor probability maps.
- Overlay visualizations combining the original MRI image with the predicted tumor region.

---

## 📊 MLflow Experiment Tracking

MLflow is integrated into the project to organize and track Deep Learning experiments.

Tracked information includes:

- Experiment and model names.
- Hyperparameters and training configurations.
- Training and validation metrics.
- Test evaluation metrics.
- Model performance comparisons.
- Experiment runs and results.

This integration makes it easier to compare different models and analyze the effect of changing training configurations.

---

## 🖥️ Desktop Application

The desktop application connects the trained Deep Learning models with a practical MRI analysis workflow.

### Application Workflow

1. Enter patient information.
2. Upload a brain MRI image.
3. Run tumor classification.
4. Perform tumor segmentation.
5. Visualize Grad-CAM results and segmentation outputs.
6. Save patient and examination records in SQLite.
7. Generate an automated PDF examination report.

### Generated Reports

The application generates PDF reports containing relevant patient information and AI analysis results, making examination records easier to review and maintain.

---

## 🛠️ Technologies & Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Classification | Custom CNN, EfficientNet-B0 |
| Segmentation | U-Net |
| Explainable AI | Grad-CAM |
| Experiment Tracking | MLflow |
| Model Export | ONNX |
| Model Inference | ONNX Runtime |
| Database | SQLite |
| Data Processing | NumPy, Pandas |
| Image Processing | OpenCV, Pillow |
| Visualization | Matplotlib |
| PDF Generation | ReportLab |
| Desktop Application | PySide6 |

---

## 📁 Project Structure

```text
BrainTumorAI/
│
├── app/
│   ├── classification_service.py
│   ├── unet_service.py
│   └── report_service.py
│
├── models/
│   ├── BrainTumorCNN*.pth
│   ├── BrainTumorEffNet*.pth
│   ├── UNet*.pth
│   └── *.onnx
│
├── notebooks/
│   ├── Classification Experiments
│   └── Segmentation Experiments
│
├── artifacts/
│   ├── Training History
│   └── Model Comparisons
│
├── outputs/
│   ├── classification/
│   └── segmentation/
│
├── data/
│   └── MRI Images
│
├── Report/
├── requirements.txt
├── mlflow_log.py
├── export_unet_onnx.py
├── test_unet.py
└── README.md
```


---

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/RanaElmaghraby/DesktopApp_BrainTumer_Segmentation_Classification_MLFlow.git

cd DesktopApp_BrainTumer_Segmentation_Classification_MLFlow
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run MLflow

```bash
mlflow ui
```

Open the MLflow interface at:

`http://127.0.0.1:5000`

### 5. Launch the Desktop Application

Run the application's main entry-point script.

---

## 📈 Evaluation Methods

The classification models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Training and Validation Loss
- Training and Validation Accuracy

Additional visual analysis was performed using Grad-CAM and segmentation overlays.

---
---

## 📚 Learning Resources & References

Throughout the development of this project, I used several learning resources and references that helped me understand and implement different parts of the project.

### 1. Brain MRI Classification & Segmentation

- [MRI Classification – Kaggle Notebook](https://www.kaggle.com/code/ahmedfathygwely/mri-classification)
- [Brain Tumor Detection & Segmentation – Kaggle Notebook](https://www.kaggle.com/code/ahmedfathygwely/brain-tomer-detection-segmentation)

### 2. PyTorch & Deep Learning

- [Hands-On Machine Learning – Book & Notebooks](https://github.com/ageron/handson-mlp) (Starting from Chapter 10).
- [PyTorch Tutorial – YouTube](https://youtu.be/I9_gp4tErHY?si=0b0O5-ZMYJz9rdwQ)

### 3. U-Net Architecture

- [U-Net Architecture Explained – YouTube](https://youtu.be/rjDDZ79zUIo?si=gp1au543sFayB1VP)

These resources were useful references throughout the learning and development process.
## 👩‍💻 Author

**Rana Elmaghraby**

Artificial Intelligence Student | Deep Learning & Computer Vision

- GitHub: [@RanaElmaghraby](https://github.com/RanaElmaghraby)
- Project Repository: [BrainTumorAI](https://github.com/RanaElmaghraby/DesktopApp_BrainTumer_Segmentation_Classification_MLFlow)
