# 🏠 House Price Prediction using Machine Learning

An end-to-end **House Price Prediction** project built using **Python, Scikit-learn, and Streamlit**, demonstrating the complete machine learning workflow from data ingestion to model evaluation and interactive deployment.

---

## 📌 Project Overview

The objective of this project is to predict house prices based on various property features such as size, number of rooms, and other attributes.  
The project showcases a complete machine learning pipeline including data preprocessing, feature engineering, model training, evaluation, cross-validation, and deployment using a clean Streamlit user interface.

This project is designed to demonstrate **real-world ML practices** suitable for **AI/ML Internship and Entry-Level roles**.

---

## 🚀 Features

- Upload custom house price datasets (CSV format)
- Dynamic target column selection
- Automatic data preprocessing
- Handling of numerical and categorical features
- One-hot encoding for categorical variables
- Comparison of multiple machine learning models
- Model evaluation using:
  - R² Score
  - RMSE
  - 5-Fold Cross-Validation
- Feature importance analysis (Random Forest)
- Interactive house price prediction using Streamlit UI

---

## 🧠 Machine Learning Models Used

### 1. Linear Regression
- Baseline regression model
- Simple and interpretable
- Used for comparison

### 2. Random Forest Regressor
- Handles non-linear relationships
- Reduces overfitting using ensemble learning
- Provides feature importance
- Achieved better generalization performance

---

## 🔁 Model Evaluation Techniques

- **Train-Test Split (80/20)**
- **R² Score** to measure goodness of fit
- **Root Mean Squared Error (RMSE)** to measure prediction error
- **5-Fold Cross-Validation** to ensure stable and reliable performance across multiple data splits

---

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Libraries:**
  - Pandas
  - NumPy
  - Scikit-learn
  - Streamlit
  - Joblib
- **Tools:** VS Code
- **Deployment:** Streamlit (local / cloud-ready)

---

## 📂 Project Structure

House-Price-Prediction/
│
├── app.py # Main Streamlit application
├── README.md # Project documentation
├── requirements.txt # Python dependencies
