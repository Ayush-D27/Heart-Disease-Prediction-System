# Heart Disease Prediction System

## Overview

This project is a machine learning-based web application that predicts the likelihood of heart disease using patient clinical data. It provides a simple and interactive interface where users can enter medical parameters and receive instant heart disease risk predictions using a trained K-Nearest Neighbors (KNN) model.

---

## Features

* Real-time heart disease prediction (High Risk / Low Risk)
* Interactive UI built using Streamlit
* Data preprocessing with One-Hot Encoding and StandardScaler
* Comparison of multiple machine learning classification models
* Prediction confidence score
* Health recommendations based on prediction
* Downloadable prediction report
* Clean and responsive user interface

---

## Tech Stack

* Language: Python
* Libraries:

  * Pandas
  * NumPy
  * Scikit-learn
  * Joblib
  * Streamlit
  * Matplotlib
  * Seaborn

---

## Dataset Information

* Dataset used: Heart Disease Dataset
* The dataset contains patient clinical and physiological information.
* Categorical features are transformed using One-Hot Encoding.
* Numerical features are standardized using StandardScaler.
* Includes:

  * Age
  * Sex
  * Chest Pain Type
  * Resting Blood Pressure
  * Cholesterol
  * Fasting Blood Sugar
  * Resting ECG
  * Maximum Heart Rate
  * Exercise-Induced Angina
  * Oldpeak
  * ST Slope
  * HeartDisease (Target)

Dataset Link: https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

---

## Model Performance

| Model | Accuracy | F1 Score |
|--------|---------:|---------:|
| Logistic Regression | 87.50% | 0.8878 |
| K-Nearest Neighbors (KNN) | **88.59%** | **0.8986** |
| Naive Bayes | 86.96% | 0.8788 |
| Decision Tree | 76.09% | 0.7732 |
| SVM (RBF Kernel) | 86.41% | 0.8804 |

Selected Model: **K-Nearest Neighbors (KNN)**

---

## How It Works

1. User enters patient medical details.
2. Input data is converted into model-compatible format.
3. Features are encoded and scaled using the trained StandardScaler.
4. The trained KNN model predicts whether the patient is at:

   * High Risk
   * Low Risk

5. Prediction confidence and health recommendations are displayed instantly on the UI.
6. User can download the prediction report.

---

## Setup Instructions

1. Clone the repository:

   ```bash
   git clone https://github.com/Ayush-D27/Heart-Disease-Prediction-System.git
   ```

2. Navigate to project folder:

   ```bash
   cd Heart-Disease-Prediction-System
   ```

3. Install required libraries:

   ```bash
   pip install pandas numpy scikit-learn streamlit matplotlib seaborn joblib
   ```

4. Run the application:

   ```bash
   python -m streamlit run app.py
   ```

---

## Learning Outcomes

* Understanding of supervised classification algorithms
* Data preprocessing and feature engineering
* One-Hot Encoding of categorical features
* Feature scaling using StandardScaler
* Machine learning model comparison
* Model deployment using Streamlit
* Integration of machine learning models with web applications
* Version control using Git and GitHub
