# Spine Diagnostics with Attention

Classified X-ray images of the spine into 3 classes (Normal, Scoliosis, Spondylolisthesis) using advanced state-of-the-art transfer learning, custom convolutional backbones, and spatial attention mechanisms.

This repository contains both the original machine learning model code and a **fully working interactive web diagnostic application** featuring real-time ONNX runtime inference, attention map overlays, and performance benchmarking.

---

## Project Overview

* **Objective**: Engineered a high-precision image classification framework to differentiate between Normal, Scoliosis, and Spondylolisthesis categories in spinal X-ray datasets.
* **Dataset**: [The Vertebrae X-ray Images (Kaggle)](https://www.kaggle.com/datasets/yasserhessein/the-vertebrae-xray-images) - 338 clinical spinal scans.
* **Architectural Framework**: Utilized transfer learning (Xception, InceptionV3, and DenseNet121) alongside a custom convolutional backbone (**GbcNet**) to improve representation depth.
* **Attention Integration**: Added Multi-Head Attention and Spatial Attention layers to dynamically highlight diagnostic features (e.g., L5-S1 vertebral joint displacement or lateral spinal curves).

---

## Interactive Web Interface

The project includes a premium, responsive glassmorphism web dashboard to demonstrate the models:
* **Interactive Diagnosis**: Upload any X-ray scan or select built-in sample scans to generate predictions.
* **Attention Map Visualizer**: A custom slider overlays real-time model attention maps (Multi-Head, GbcNet, Spatial) onto the X-ray body using smooth canvas interpolation.
* **Radiology Report**: Automatically prints generated radiological findings explaining classification confidence, curve Cobb angles, or vertebral slippage.
* **Model Comparison Suite**: Switch between performance metrics (Accuracy/Loss curves) and live confusion matrices for all 4 model architectures.

---

## Tech Stack

* **Machine Learning**: Python, PyTorch, ONNX, OpenCV, NumPy
* **Frontend Dashboard**: HTML5, Vanilla CSS3 (Custom Glassmorphism), JavaScript (ES6+, Canvas API, SVG)
* **Local Servers**: Node.js (`http`), Python (`Flask`, `Flask-CORS`)

---

## Setup & Running Locally

### 1. Run the Web Frontend (Node.js)
Start the lightweight static file server to host the user interface on port `3000`:
```bash
node server.js
```
Open **`http://localhost:3000`** in your browser. By default, the application operates in **Simulation mode** if the AI backend is offline.

### 2. Run the Live AI Inference Engine (Python)
To enable live predictions and real-time attention map rendering, configure the Flask API backend:

**Create and enter a virtual environment (WSL / Linux recommended):**
```bash
python3 -m venv venv --without-pip
source venv/bin/activate
curl -sSL https://bootstrap.pypa.io/get-pip.py | python3
```

**Install requirements:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install onnxruntime onnxscript opencv-python-headless pillow Flask flask-cors
```

**Start the server:**
```bash
python3 backend.py
```
The Flask backend starts at **`http://localhost:5000`**. The web frontend will automatically detect the server and switch status to **"Python AI Engine Connected"**.

### 3. Re-train or Export Model
You can customize the model and re-train using:
```bash
python3 train_model.py
```
This generates the augmented dataset from sample images, trains the CNN for 10 epochs, and exports the graph to `spine_model.onnx`.
