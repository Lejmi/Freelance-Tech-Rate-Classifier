# 💼 Freelance Tech Rate Classifier

> **Predict budget ranges for freelance tech missions using Machine Learning**

A multiclass classification project that predicts whether a freelance tech mission will have a **Low**, **Medium**, or **High** budget based on its description, required skills, and client information — using ~60,000 real Upwork job listings.

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.56-red?logo=streamlit)

---

## 👥 Authors

- **Abdelmajid TABESSI**
- **Ahmed Ameur Lejmi**

## 📋 Problem Statement

Freelance developers often struggle to estimate the fair market value of a project before bidding. This project builds a classifier that, given a job description and required skills, predicts the expected budget range — helping freelancers make informed bidding decisions.

**Type:** Multiclass Classification (Low / Medium / High budget)

## 📊 Dataset

| Item | Details |
|------|---------|
| **Source** | [Kaggle — Upwork Freelance Jobs ~60K](https://www.kaggle.com/datasets/milanvaddoriya/upwork-freelance-jobs-60k) |
| **Size** | ~60,000 job listings |
| **Features** | Job title, description, skills/tech stack, client country, budget |
| **Target** | Budget range (3 classes: Low, Medium, High) |

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/freelance-tech-rate-classifier.git
cd freelance-tech-rate-classifier

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running the Notebooks

```bash
# Start Jupyter
jupyter notebook notebooks/
```

1. Run `01_EDA.ipynb` first — Exploratory Data Analysis
2. Run `02_Modeling.ipynb` — Preprocessing, Training & Evaluation

### Running the Streamlit App

```bash
streamlit run app/streamlit_app.py
```

## 📁 Project Structure

```
├── data/                        # Dataset (CSV)
├── notebooks/
│   ├── 01_EDA.ipynb             # Exploratory Data Analysis
│   └── 02_Modeling.ipynb        # Preprocessing + Modeling
├── src/                         # Modular Python scripts
│   ├── preprocessing.py         # Data cleaning & feature engineering
│   ├── model.py                 # Training & evaluation functions
│   └── utils.py                 # Visualization helpers
├── app/
│   └── streamlit_app.py         # Interactive web application
├── models/                      # Saved trained models
├── requirements.txt             # Python dependencies
├── README.md                    # This file
└── .gitignore
```

## 🔬 Methodology

### 1. Exploratory Data Analysis (EDA)
- Distribution analysis of budgets and features
- Missing values assessment and handling
- Geographic and skills trend analysis
- Word cloud visualizations

### 2. Preprocessing & Feature Engineering
- Text cleaning (lowercase, HTML removal, stopwords)
- TF-IDF vectorization of job descriptions & skills
- Categorical encoding (country)
- Class imbalance handling (SMOTE)

### 3. Models Trained
| # | Algorithm | Purpose |
|---|-----------|---------|
| 1 | **Logistic Regression** | Linear baseline, interpretable |
| 2 | **Random Forest** | Robust ensemble method |
| 3 | **XGBoost** | State-of-the-art gradient boosting |

### 4. Evaluation Metrics
- Accuracy
- F1-Score (Macro & Weighted)
- ROC-AUC (One-vs-Rest)
- Confusion Matrix
- Classification Report

### 5. Hyperparameter Optimization
- GridSearchCV / RandomizedSearchCV with 5-fold stratified cross-validation

## 📈 Results

| Model | Accuracy | F1 (Macro) | F1 (Weighted) |
|-------|----------|------------|---------------|
| Logistic Regression | 0.6499 | 0.6403 | 0.6425 |
| Random Forest | 0.7190 | 0.7117 | 0.7139 |
| XGBoost | 0.7211 | 0.7163 | 0.7183 |

### 🏆 Best Model

- **Best overall model:** XGBoost
- **ROC-AUC (OvR):** 0.8761
- **Best hyperparameters:** `subsample=0.8`, `n_estimators=300`, `max_depth=10`, `learning_rate=0.1`

### 📌 Interpretation

- XGBoost achieved the highest performance across all key metrics.
- Random Forest delivered competitive results and remains a strong, robust alternative.
- Logistic Regression provides a useful linear baseline but underperforms ensemble methods on this task.

## 🖥️ Streamlit Application

The interactive web app provides:
- **Home** — Dataset overview and quick statistics
- **Predict** — Enter a job description to get a budget prediction
- **EDA Dashboard** — Interactive visualizations with Plotly
- **Model Comparison** — Performance metrics across all models

## 🛠️ Tech Stack

- **Python** — Core language
- **pandas / numpy** — Data manipulation
- **scikit-learn** — ML algorithms and evaluation
- **XGBoost** — Gradient boosting
- **NLTK** — Text preprocessing
- **matplotlib / seaborn** — Static visualizations
- **Plotly** — Interactive charts
- **Streamlit** — Web application

## 📄 License

This project is for educational purposes as part of a Machine Learning course.
