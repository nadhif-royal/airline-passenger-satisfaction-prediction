# 🛫 Airline Passenger Satisfaction: End-to-End ML Classification Pipeline

## 📌 Project Overview

This repository contains a robust, end-to-end Machine Learning classification pipeline designed to predict airline passenger satisfaction. Building upon previous Exploratory Data Analysis (EDA), this project focuses on strict data engineering principles, including anti-leakage preprocessing, rigorous model benchmarking, and business-centric error analysis.

The finalized model is capable of predicting whether a passenger will be "satisfied" or "neutral or dissatisfied" based on their flight data and survey ratings, allowing the airline's Customer Experience (CX) team to proactively address service bottlenecks.

**Program:** Google Developer Groups on Campus (GDGoC) Universitas Brawijaya 2026 - Machine Learning Study Jam (Chapter 3 Challenge).

## 🎯 Machine Learning Architecture

The pipeline is meticulously crafted to prevent data leakage and ensure production readiness:

1. **Train-Validation Split:** Applied stratified sampling (`stratify=y`) to maintain the target class ratio (56.6% neutral/dissatisfied vs. 43.3% satisfied) across training and validation sets.
2. **Anti-Leakage Preprocessing:** Engineered a secure workflow using Scikit-Learn's `ColumnTransformer` and `Pipeline`:
* **Numerical Features:** Processed via `SimpleImputer(strategy='median')` followed by `StandardScaler()`.
* **Categorical Features:** Processed via `SimpleImputer(strategy='most_frequent')` followed by `OneHotEncoder(handle_unknown='ignore')`.


3. **Model Benchmarking:** Evaluated multiple algorithms against a baseline `DummyClassifier`:
* Logistic Regression
* Decision Tree
* Random Forest



## 📊 Model Performance & Validation

The baseline model (predicting the majority class) only achieved an Accuracy and F1-Score of **~0.56**. By implementing the preprocessing pipeline and advanced algorithms, the performance drastically improved.

**Leaderboard Results:**

1. **Random Forest:** F1-Weighted = **0.963** (Accuracy: 0.963) 🏆
2. **Decision Tree:** F1-Weighted = **0.945** (Accuracy: 0.945)
3. **Logistic Regression:** F1-Weighted = **0.876** (Accuracy: 0.876)

**Cross-Validation:**
To ensure algorithmic stability and rule out overfitting, the winning Random Forest model was subjected to a 3-fold Stratified Cross-Validation, yielding a highly consistent **CV Mean F1-Score of 0.961**.

## 🔍 Error Analysis & Business Edge Cases

To further understand the model's limitations and real-world behavior, a targeted error analysis was conducted on the validation misclassifications:

1. **The Short-Haul Premium Bias:** The model struggles to accurately predict satisfaction for Business Class passengers on short-haul flights (e.g., < 200 miles). Despite actual high satisfaction, the model tends to predict "neutral or dissatisfied," indicating a learned bias that associates high satisfaction primarily with medium-to-long-haul flights.
2. **The "Wi-Fi vs. Delay" Paradox:** In extreme edge cases (e.g., 162 minutes of departure delay), the model falsely predicted a passenger as "satisfied" simply because they gave a high rating (4/5) for Inflight Wi-Fi. This reveals that the model heavily weighs digital amenities and can be "tricked" into ignoring the severe negative impact of massive operational delays.

## 🚀 How to Run

1. Clone this repository:
```bash

git clone https://github.com/nadhif-royal/airline-passenger-satisfaction-prediction.git

```
2. Navigate to the project directory:
```bash
cd airline-passenger-satisfaction-prediction

```

3. Install the required dependencies:
```bash



pip install pandas numpy matplotlib scikit-learn joblib

```
4. Open the Jupyter Notebook to explore the code:
```bash
jupyter notebook NadhifRifatRasendriya_Chapter3_Challenge.ipynb

```

*Note: The finalized trained model (`best_airline_model.joblib`) is excluded from this repository via `.gitignore` due to GitHub's file size limitations (approx. 82MB).*

## 👨‍💻 Author

**Nadhif Rif'at Rasendriya**

*Data Science & Product Management Enthusiast*

Connect with me on [LinkedIn](https://www.linkedin.com/in/royalnadhif50)
