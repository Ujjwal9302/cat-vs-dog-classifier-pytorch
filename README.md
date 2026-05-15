# 🐶 Dog vs Cat Classifier

A Deep Learning based Dog vs Cat image classifier built using PyTorch and Streamlit.

This project uses a custom Convolutional Neural Network (CNN) trained on the Microsoft Dogs vs Cats dataset and allows real-time image prediction through a simple Streamlit web app.

---

## 🚀 Features

- Custom CNN built from scratch using PyTorch
- Image preprocessing and normalization
- Data augmentation using RandomHorizontalFlip
- GPU support with CUDA
- Model saving/loading using `.pth`
- Real-time prediction using Streamlit
- Handles corrupted images in dataset
- Clean and beginner-friendly implementation

---

## 🧠 Tech Stack

- Python
- PyTorch
- Torchvision
- Streamlit
- Pillow (PIL)

---

## 📂 Project Structure


.
├── train.py
├── predict.py
├── dogcat.pth
└── PetImages
    ├── Cat
    └── Dog
🏋️ Train the Model

## How to run?
- python train.py

The trained model will be saved as:
- dogcat.pth
🌐 Run the Web App
streamlit run predict.py

Upload a dog or cat image and the model predicts the class in real-time.

---
## 📊 Model Details
Image Size
128 × 128 RGB Images
CNN Architecture
Convolution Layers
ReLU Activation
MaxPooling
Dropout
Fully Connected Layers
Training Configuration
Optimizer: Adam
Loss Function: CrossEntropyLoss
Epochs: 20
Batch Size: 64

---

## 📈 Accuracy

Achieved approximately 92% accuracy on the test dataset using a custom CNN architecture.

---
## 📸 Demo

### Main App

![Main App](images/streamlit_app.png)

### Dog Prediction

![Dog Prediction](images/dog_prediction.png)

