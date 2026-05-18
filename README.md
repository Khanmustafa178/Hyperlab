# Hyperlab : A Hyperspectral Image Classification System

<img src="images/flowchart.png" width="600">

## Overview of Hyperspectral Imaging

Hyperspectral Imaging (HSI) is an advanced imaging technology that captures image information across hundreds of narrow and contiguous spectral bands of the electromagnetic spectrum. Unlike traditional RGB images that contain only three color channels (Red, Green, and Blue), hyperspectral images provide detailed spectral information for each pixel in the scene.

Each material reflects and absorbs electromagnetic radiation differently across wavelengths, producing a unique spectral signature. These spectral signatures help in identifying and distinguishing various materials, objects, and land-cover classes with high precision.

<img src="images/HSIcube.png" width="600">

A hyperspectral image is generally represented as a three-dimensional data cube consisting of:

- Spatial dimension (X-axis)
- Spatial dimension (Y-axis)
- Spectral dimension (λ-axis)

This rich spectral information makes HSI highly suitable for complex image analysis tasks.

## Hyperspectral Image Classification

Hyperspectral Image Classification is the process of assigning a class label to each pixel in a hyperspectral image based on its spectral and spatial characteristics.

The primary goal of HSI classification is to accurately identify different materials or land-cover categories present in the scene. Due to the high dimensionality and spectral complexity of hyperspectral data, traditional machine learning techniques often face challenges such as:

- High dimensionality
- Spectral redundancy
- Limited labeled samples
- Noise and variability
- Spatial-spectral correlation

To overcome these challenges, deep learning techniques have become increasingly popular because of their ability to automatically learn discriminative spectral-spatial features from hyperspectral data.

Common deep learning approaches used in HSI classification include:

- Convolutional Neural Networks (CNNs)
- Recurrent Neural Networks (RNNs)
- Long Short-Term Memory Networks (LSTMs)
- Residual Networks (ResNet)
- Dense Networks (DenseNet)
- Transformer-based models
- Hybrid spectral-spatial architectures

These methods significantly improve classification accuracy and robustness compared to traditional approaches.

## Applications of Hyperspectral Imaging

Hyperspectral imaging has a wide range of applications in scientific research, industry, agriculture, defense, and environmental monitoring.

### Remote Sensing and Land Cover Mapping

- Urban area classification
- Vegetation analysis
- Soil classification
- Water body detection
- Forest monitoring

### Agriculture

- Crop health monitoring
- Disease detection
- Precision farming
- Soil nutrient analysis
- Yield prediction

### Environmental Monitoring

- Pollution detection
- Climate monitoring
- Disaster assessment
- Mineral exploration

### Defense and Surveillance

- Target detection
- Military surveillance
- Camouflage detection
- Object tracking


## About HyperLab

HyperLab is a deep learning-based software system developed for Hyperspectral Image (HSI) Classification.
The software provides an interactive graphical user interface (GUI) using Gradio for loading hyperspectral datasets, applying PCA dimensionality reduction,
training multiple deep learning models, and visualizing classification results.
The system supports various deep learning architectures including:

- 1D CNN
- 2D CNN
- 3D CNN
- RNN
- LSTM
- ResNet50
- DenseNet121
- EfficientNetB0
- MobileNetV2

HyperLab is designed for researchers, students, and practitioners working in:

- Remote Sensing
- Hyperspectral Imaging
- Machine Learning
- Deep Learning
- Pattern Recognition

## Author

Mohd Mustafa Khan, Brajesh Kumar
Junior Research Fellow (ANRF)
Specialization: Deep Learning and Remote Sensing

# HyperLab: A Hyperspectral Image Classification System

## Overview

**HyperLab** is a deep learning-based software system developed for **Hyperspectral Image (HSI) Classification**. The software provides an interactive and user-friendly graphical user interface (GUI) using **Gradio** for loading hyperspectral datasets, applying dimensionality reduction, training multiple deep learning models, and visualizing classification results.

HyperLab is designed to simplify the complete workflow of hyperspectral image classification for researchers, students, and practitioners working in remote sensing and artificial intelligence domains.

The software integrates several machine learning and deep learning techniques into a single platform, allowing users to perform preprocessing, model training, evaluation, and visualization without requiring extensive coding experience.

---

# What are Hyperspectral Images?

Hyperspectral Imaging (HSI) is an advanced imaging technology that captures information from hundreds of narrow and contiguous spectral bands across the electromagnetic spectrum.

Unlike conventional RGB images that contain only three color channels (Red, Green, Blue), hyperspectral images contain detailed spectral information for each pixel in the image. This rich spectral information enables accurate identification and classification of materials present in the scene.

A hyperspectral image is generally represented as a **three-dimensional data cube** consisting of:

* **Spatial Dimension (X-axis)**
  Represents the horizontal spatial information of the scene.

* **Spatial Dimension (Y-axis)**
  Represents the vertical spatial information of the scene.

* **Spectral Dimension (λ-axis)**
  Represents spectral reflectance values captured across multiple wavelengths.

The spectral signature of each pixel helps distinguish between different materials such as vegetation, soil, water bodies, buildings, and minerals.

---

# Hyperspectral Image Classification

Hyperspectral Image Classification is the process of assigning a class label to each pixel in a hyperspectral image based on its spectral and spatial characteristics.

The objective is to accurately identify land-cover categories or material types present in the image.

Traditional machine learning techniques often face challenges due to:

* High dimensionality of HSI data
* Spectral redundancy
* Limited labeled samples
* Spatial variability
* Noise and mixed pixels

Deep learning approaches have significantly improved classification performance by automatically learning discriminative spectral-spatial features from hyperspectral datasets.

HyperLab integrates several deep learning architectures for efficient HSI classification.

---

# Applications of Hyperspectral Imaging

Hyperspectral imaging has numerous real-world applications in various domains:

## Agricultural Monitoring

* Crop health analysis
* Disease detection
* Precision agriculture
* Soil quality assessment
* Yield estimation

## Environmental Monitoring

* Forest monitoring
* Water quality analysis
* Pollution detection
* Climate studies
* Wetland monitoring

## Mineral Exploration

* Mineral mapping
* Geological analysis
* Surface composition identification

## Urban and Land Cover Mapping

* Land-use classification
* Urban growth analysis
* Infrastructure monitoring

## Defense and Surveillance

* Target detection
* Camouflage identification
* Military reconnaissance

## Medical and Biomedical Imaging

* Tissue analysis
* Disease diagnosis
* Cancer detection

## Disaster Management

* Flood mapping
* Wildfire monitoring
* Earthquake damage assessment

---

# Features

HyperLab provides a wide range of functionalities for hyperspectral image analysis and classification.

## Dataset Handling

* Upload hyperspectral `.mat` datasets
* Upload ground truth `.mat` files
* Automatic dataset information extraction
* Supports benchmark HSI datasets

## Preprocessing

* PCA-based dimensionality reduction
* Data normalization using StandardScaler
* Feature reduction for computational efficiency

## Deep Learning Models

The software supports multiple deep learning architectures including:

* 1D CNN
* 2D CNN
* 3D CNN
* RNN
* LSTM
* ResNet50
* DenseNet121
* EfficientNetB0
* MobileNetV2

## Training Configuration

* Adjustable training percentage
* Custom epochs
* Configurable batch size
* Optimizer selection
* Learning rate adjustment
* Verbose mode selection

## Result Visualization

* Classification map generation
* Confusion matrix visualization
* Class-wise accuracy table
* Overall Accuracy (OA)
* Average Accuracy (AA)
* Kappa coefficient
* Color map visualization

## Interactive GUI

* Easy-to-use Gradio interface
* Tab-based workflow
* Real-time interaction
* Visual output display

---

# Supported Benchmark Datasets

HyperLab supports several standard hyperspectral datasets widely used in research:

* Indian Pines
* Salinas
* Pavia University
* Botswana
* Kennedy Space Center (KSC)

---

# Software Architecture

The workflow of HyperLab consists of the following major stages:

1. Dataset Upload
2. PCA Dimensionality Reduction
3. Data Normalization
4. Model Selection
5. Deep Learning Training
6. Prediction
7. Accuracy Evaluation
8. Visualization and Analysis

---

# Technologies Used

## Programming Language

* Python

## Deep Learning Framework

* TensorFlow
* Keras

## GUI Framework

* Gradio

## Scientific Computing Libraries

* NumPy
* SciPy
* Pandas
* Matplotlib
* Seaborn
* Scikit-learn

---

# Installation

## Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/hyperlab.git
cd hyperlab
```

---

## Step 2: Create Virtual Environment (Optional)

```bash
python -m venv hyperlab_env
```

### Activate Environment

#### Windows

```bash
hyperlab_env\Scripts\activate
```

#### Linux / Mac

```bash
source hyperlab_env/bin/activate
```

---

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Required Packages

```bash
pip install gradio
pip install numpy
pip install scipy
pip install matplotlib
pip install pandas
pip install seaborn
pip install scikit-learn
pip install tensorflow
```

---

# Running the Software

Run the following command:

```bash
python app.py
```

After execution, Gradio will generate a local URL such as:

```bash
http://127.0.0.1:7860
```

Open the URL in your browser.

---

# Dataset Format

The software accepts:

* Hyperspectral Image file (`.mat`)
* Ground Truth file (`.mat`)

## Example

```text
Indian_pines_corrected.mat
Indian_pines_gt.mat
```

---

# GUI Tabs

## 1. Upload Dataset

This tab allows users to:

* Upload hyperspectral datasets
* Upload ground truth files
* Display dataset information
* View dataset dimensions and class count

---

## 2. PCA

This tab is used for dimensionality reduction.

Users can:

* Select PCA components
* Apply PCA transformation
* Reduce spectral redundancy

---

## 3. Model Training

Users can configure training parameters including:

* Model selection
* Epochs
* Batch size
* Optimizer
* Learning rate
* Training sample percentage

---

## 4. Results

The results tab displays:

* Overall Accuracy (OA)
* Average Accuracy (AA)
* Kappa Score
* Classification Map
* Confusion Matrix
* Class-wise Accuracy Table
* Color Map

---

# Supported Models

| Model          | Type              |
| -------------- | ----------------- |
| 1D CNN         | Spectral          |
| 2D CNN         | Spatial           |
| 3D CNN         | Spectral-Spatial  |
| RNN            | Sequential        |
| LSTM           | Sequential        |
| ResNet50       | Transfer Learning |
| DenseNet121    | Transfer Learning |
| EfficientNetB0 | Transfer Learning |
| MobileNetV2    | Transfer Learning |

---

# Output Visualizations

## Classification Map

Generated using:

```python
cmap='nipy_spectral'
```

---

## Confusion Matrix

Generated using:

```python
sns.heatmap()
```

---

## Color Map

Generated using:

```python
cmap='jet'
```

---

# Example Results

The software can generate:

* Pixel-wise classification maps
* Confusion matrices
* Class-wise accuracies
* Overall classification metrics
* Kappa coefficients
* Color-coded prediction maps

---

# Applications

HyperLab can be used in several research and industrial domains including:

* Agricultural Monitoring
* Mineral Mapping
* Environmental Monitoring
* Land Cover Classification
* Urban Planning
* Precision Agriculture
* Disaster Monitoring
* Remote Sensing Research

---

# Future Enhancements

Future versions of HyperLab may include:

* Transformer-based HSI models
* Vision Transformers (ViT)
* ConvFormer integration
* Attention mechanisms
* SRGAN integration
* Model saving/loading
* GPU optimization
* Real-time prediction
* Cloud deployment support

---

# Repository Structure

```text
HyperLab/
│
├── app.py
├── README.md
├── requirements.txt
├── datasets/
├── screenshots/
├── outputs/
├── images/
└── models/
```

---

# Screenshots

You can add screenshots here:

```text
screenshots/homepage.png
screenshots/results.png
```

Example:

```markdown
![Homepage](screenshots/homepage.png)

![Results](screenshots/results.png)
```

---

# Author

**Mohd Mustafa Khan**
M.Tech in Electronic Circuit and System Design
Specialization: Machine Learning and Artificial Intelligence

---

# Citation

If you use this software in your research, please cite:

```text
HyperLab: A Hyperspectral Image Classification System
Developed by Mohd Mustafa Khan
```

---

# License

This project is licensed under the MIT License.

---

# Acknowledgment

This work is inspired by ongoing research in:

* Hyperspectral Image Classification
* Deep Learning
* Remote Sensing
* Spectral-Spatial Learning
* Artificial Intelligence

---

# Contact

For queries, suggestions, or collaboration:

* Email: [your_email@example.com](mailto:your_email@example.com)
* GitHub: your_github_profile
