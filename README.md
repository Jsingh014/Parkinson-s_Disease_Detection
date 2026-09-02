# 🧠 Parkinson's Disease Detection using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=flat&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning pipeline designed to detect **Parkinson's Disease (PD)** using biomedical voice frequency and vocal tremor parameters. By leveraging clinical acoustics data and ensemble classification algorithms, this project aims to support early non-invasive screening for neurodegenerative disorders.

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Dataset Architecture](#-dataset-architecture)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Model Comparison & Results](#-model-comparison--results)
- [Installation & Setup](#-installation--setup)
- [Usage Guide](#-usage-guide)
- [Project Directory](#-project-directory)
- [License](#-license)

---

## 🔍 Overview

Parkinson's disease is a progressive neurological disorder that affects movement and vocal cords. Vocal impairment (dysphonia) occurs in over 90% of early-stage Parkinson's patients. This project applies supervised machine learning techniques on biomedical voice measurement features to distinguish healthy individuals from Parkinson's patients.

---

## 📊 Dataset Architecture

The dataset (`parkinsons (1).csv`) comprises **195 voice recordings** from 31 individuals (23 with Parkinson's disease). Each record contains 22 biomedical voice parameters:

| Feature Category | Features Included | Description |
| :--- | :--- | :--- |
| **Vocal Frequency** | `MDVP:Fo(Hz)`, `MDVP:Fhi(Hz)`, `MDVP:Flo(Hz)` | Average, maximum, and minimum vocal fundamental frequencies. |
| **Jitter Metrics** | `MDVP:Jitter(%)`, `MDVP:Jitter(Abs)`, `MDVP:RAP`, `MDVP:PPQ`, `Jitter:DDP` | Several measures of variation in fundamental frequency (frequency instability). |
| **Shimmer Metrics** | `MDVP:Shimmer`, `MDVP:Shimmer(dB)`, `Shimmer:APQ3`, `Shimmer:APQ5`, `MDVP:APQ`, `Shimmer:DDA` | Several measures of variation in amplitude (amplitude instability). |
| **Noise Ratios** | `NHR`, `HNR` | Noise-to-Harmonic ratio & Harmonic-to-Noise ratio assessing voice clarity. |
| **Nonlinear Measures** | `RPDE`, `DFA`, `spread1`, `spread2`, `D2`, `PPE` | Recurrence period density, signal fractal dimension, and Pitch Period Entropy. |
| **Target Label** | `status` | `1` = Parkinson's Disease Positive, `0` = Healthy Control. |

---

## ⚙️ Machine Learning Workflow

```
[ Biomedical Voice Features CSV ]
                │
                ▼
  [ Exploratory Data Analysis & EDA ]
                │
                ▼
 [ Feature Cleaning (Drop ID/Name) ]
                │
                ▼
  [ Train-Test Split (80/20 Stratified) ]
                │
                ▼
[ Model Benchmarking (Logistic Regression, SVC, Random Forest) ]
                │
                ▼
   [ Hyperparameter Tuning (GridSearchCV) ]
                │
                ▼
 [ Optimized Random Forest Classifier ]
```

---

## 📈 Model Comparison & Results

Multiple classification models were trained and benchmarked:

| Model | Algorithm | Hyperparameter Optimization |
| :--- | :--- | :--- |
| **Model 1** | Logistic Regression | Baseline |
| **Model 2** | Support Vector Machine (SVC) | Radial Basis Function (RBF) Kernel |
| **Model 3 (Best)** | **Random Forest Classifier** | **GridSearchCV Tuned** (`n_estimators=100`, `max_depth=12`, `min_samples_split=2`) |

> **Key Takeaway**: Ensembled **Random Forest Classifier** achieved the highest accuracy and stability across cross-validation splits, making it the selected model for clinical screening simulation.

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Jsingh014/Parkinson-s_Disease_Detection.git
cd Parkinson-s_Disease_Detection
```

### 2. Set Up Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

---

## 💻 Usage Guide

Launch the Jupyter Notebook environment:
```bash
jupyter notebook ParkinsonDisease.ipynb
```

Execute cells sequentially to:
1. Load and inspect the dataset (`parkinsons (1).csv`).
2. Plot correlation heatmaps across acoustic voice features.
3. Train Logistic Regression, SVC, and Random Forest baseline models.
4. Execute `GridSearchCV` hyperparameter tuning for optimal classifier weights.

---

## 📁 Project Directory

```
Parkinson-s_Disease_Detection/
│
├── ParkinsonDisease.ipynb     # Jupyter Notebook containing full EDA, pipeline & training
├── parkinsons (1).csv         # Dataset containing voice acoustic features & status
├── README.md                  # Project overview, model metrics & setup guide
└── DESCRIPTION.md             # In-depth technical architecture & feature dictionary
```

---

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.
