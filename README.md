# 💳 Credit Card Approval Predictor

A modular machine learning web app that uses **4 classification models with GridSearchCV tuning** to predict credit card application approvals — built with scikit-learn, XGBoost, SMOTE, and Gradio.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Gradio](https://img.shields.io/badge/Gradio-4.0%2B-orange?logo=gradio)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

This project trains and compares **4 machine learning models** on the [UCI Credit Approval dataset](https://archive.ics.uci.edu/ml/datasets/Credit+Approval). It tackles real-world challenges: missing values, categorical features, class imbalance (SMOTE), and automatic hyperparameter tuning (GridSearchCV). The Gradio frontend provides a pipeline viewer and a client profile form with approval probability gauges.

| Model | Tuning |
|---|---|
| Logistic Regression | GridSearchCV over C, solver, max_iter |
| Random Forest | GridSearchCV over n_estimators, max_depth |
| XGBoost | GridSearchCV over n_estimators, learning_rate, max_depth |
| SVM | GridSearchCV over C, kernel, gamma |

---

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/credit-card-approval-predictor.git
cd credit-card-approval-predictor
```

### 2. Create a virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
python main.py
```

The app opens automatically at `http://127.0.0.1:7860`

---

## 🗂️ Project Structure

```
credit-card-approval-predictor/
│
├── main.py            # Entry point — orchestrates all modules
├── data_loader.py     # Download, clean, encode, scale, SMOTE
├── models.py          # Model definitions and GridSearchCV training
├── evaluation.py      # Metrics, confusion matrix, ROC curve charts
├── ui.py              # All Gradio layout and callbacks
├── requirements.txt   # Python dependencies
├── .gitignore
├── LICENSE
└── README.md
```

---

## 📊 Dataset

| Property | Detail |
|---|---|
| Source | [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Credit+Approval) |
| Downloaded | Automatically at runtime |
| Rows | 690 applications |
| Target | `ApprovalStatus` — + (approved) / − (rejected) |
| Missing values | Imputed (median for numeric, mode for categorical) |
| Class imbalance | Handled with SMOTE on training set |

---

## 🤖 Models & Methodology

- **Train/test split:** 80% / 20% stratified
- **Preprocessing:** `LabelEncoder` → `StandardScaler` → SMOTE
- **Tuning:** `GridSearchCV` with 5-fold CV, scored on F1
- **Evaluation:** Accuracy, Precision, Recall, F1, ROC-AUC

---

## 🧩 App Features

- **🔄 Pipeline Viewer** — Visual diagram of the full data pipeline with step-by-step logs and best hyperparameters found by GridSearchCV
- **👤 Client Profile** — Input applicant details and get approval probability gauges + verdict from all 4 models
- **📊 Model Metrics** — Accuracy, Precision, Recall, F1, ROC-AUC table and bar chart with 🏆 best-in-class badges
- **📈 ROC & Confusion** — ROC curves and confusion matrices for all models
- **📋 Dataset Info** — Feature descriptions and preprocessing details

---

## 📦 Requirements

```
gradio>=4.0.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
imbalanced-learn>=0.11.0
matplotlib>=3.7.0
requests>=2.28.0
```

---

## 🛠️ Extending the Project

- [ ] Add SHAP explainability for individual predictions
- [ ] Save/load trained models with `joblib`
- [ ] Add threshold tuning slider in the UI
- [ ] Try the [LendingClub Loan Data](https://www.datacamp.com/workspace/datasets/dataset-python-loans) as an alternative dataset
- [ ] Deploy to [Hugging Face Spaces](https://huggingface.co/spaces)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- Dataset: [UCI ML Repository — Credit Approval](https://archive.ics.uci.edu/ml/datasets/Credit+Approval)
- Inspired by the [DataCamp Predicting Credit Card Approvals](https://www.datacamp.com/projects/1908) guided project
