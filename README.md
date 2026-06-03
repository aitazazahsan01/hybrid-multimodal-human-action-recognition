<div align="center">

# 🎯 Hybrid Multimodal Human Action Recognition System

### Deep Learning Project | PyTorch | CNN + Transformer

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)]()
[![Transformer](https://img.shields.io/badge/Transformer-Attention-orange.svg)]()
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

</div>

---

## 📖 Overview

Human Action Recognition (HAR) is an important problem in Computer Vision and Ubiquitous Computing with applications in:

- Healthcare Monitoring
- Sports Analytics
- Surveillance Systems
- Human-Computer Interaction
- Smart Environments

This project presents a **Hybrid Multimodal Human Action Recognition System** that combines:

🎥 Video Data

📱 Smartphone Sensor Data

through a unified deep learning architecture consisting of:

- MobileNetV2
- 1D Convolutional Neural Networks
- Transformer Encoder

The model learns cross-modal relationships between visual actions and inertial sensor signals to improve recognition performance.

---

## 🏗 Architecture

```text
Video Frames
      │
      ▼
 MobileNetV2
      │
      ▼
Video Feature Tokens
      │
      ├──────────────┐
      │              │
      ▼              │
                Sensor Features
                     │
                     ▼
                  1D CNN
                     │
                     ▼
               Sensor Token
                     │
                     ▼
        Transformer Encoder
                     │
                     ▼
            Cross Modal Fusion
                     │
                     ▼
              Classification
```

---

## 🔥 Key Features

✅ Multimodal Learning

✅ Video + Sensor Fusion

✅ MobileNetV2 Transfer Learning

✅ Transformer-Based Attention

✅ Mixed Precision Training (AMP)

✅ Checkpoint Saving & Resume Training

✅ Confusion Matrix Evaluation

✅ Classification Report Generation

---

## 📂 Datasets

### UCF50 Action Recognition Dataset

🔗 [kaggle.com/datasets/pypiahmad/realistic-action-recognition-ucf50](https://www.kaggle.com/datasets/pypiahmad/realistic-action-recognition-ucf50) — License: CC BY 4.0

Used for extracting visual action information from video clips.

Selected Classes:

- WalkingWithDog
- JumpingJack
- TaiChi
- PlayingGuitar
- BenchPress
- Skiing

### UCI Smartphone HAR Dataset

🔗 [kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones) — License: CC0-1.0

Used for sensor-based activity recognition.

Activities:

- WALKING
- WALKING_UPSTAIRS
- WALKING_DOWNSTAIRS
- SITTING
- STANDING
- LAYING

### Sample Data

| Video Modality (UCF50) | Sensor Modality (UCI HAR) |
|---|---|
| ![Sampled video frames](assets/video_modality_sample_frames.png) | ![Sensor acceleration signal](assets/sensor_modality_signal.png) |

*(Illustrative frames from `data_downloader.ipynb`'s sanity-check cell, which samples the first video found in the full downloaded dataset — not necessarily one of the six selected action classes.)*

---

## 🔄 Semantic Bridge Mapping

Since no synchronized video-sensor recordings were available, a semantic alignment strategy was introduced:

| Video Class | Sensor Class |
|------------|-------------|
| WalkingWithDog | WALKING |
| JumpingJack | WALKING_UPSTAIRS |
| TaiChi | STANDING |
| PlayingGuitar | SITTING |
| BenchPress | LAYING |
| Skiing | WALKING_DOWNSTAIRS |

This mapping enables multimodal training without co-recorded datasets.

---

## 🛠 Technology Stack

- Python
- PyTorch
- TorchVision
- OpenCV
- NumPy
- Pandas
- Scikit-Learn
- Matplotlib
- Seaborn
- Google Colab

Install dependencies with:

```bash
pip install -r requirements.txt
```

Note: both notebooks were written for Google Colab (they start with a `%cd /content/drive/...` and, in `data_downloader.ipynb`, pull the Kaggle token via `google.colab.userdata`). Running locally requires removing/adapting those Colab-specific cells.

---

## 📊 Model Configuration

```python
NUM_CLASSES = 6
NUM_FRAMES = 16
D_MODEL = 256
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 1e-4
```

---

## 📈 Results

### Performance

| Metric | Score |
|----------|--------|
| Validation Accuracy | 100% |
| Precision | 1.00 |
| Recall | 1.00 |
| F1 Score | 1.00 |

### Highlights

- 100% Validation Accuracy
- Perfect Classification Report
- Zero Validation Misclassifications
- Robust Cross-Modal Fusion

### Learning Curves

![Training and validation loss / accuracy curves](assets/training_learning_curves.png)

### Confusion Matrix

![Confusion matrix](assets/confusion_matrix.png)

---

## 🚀 Future Improvements

- Raw Accelerometer Signal Processing
- Optical Flow Stream Integration
- Attention Visualization
- Learnable CLS Token
- Real-Time Edge Deployment
- MMAct / UTD-MHAD Dataset Evaluation

---

## 📄 Project Report

Complete project documentation is available in:

```bash
HAR_OEL_Report.docx
```

---

## 👨‍💻 Team

- Nabeel Shan
- Saad Safi
- Muhammad Aitazaz Ahsan
- Ehtisham Ahmed

---

## ⭐ Acknowledgements

- UCF50 Dataset
- UCI Smartphone HAR Dataset
- PyTorch Team
- Google Colab

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).
