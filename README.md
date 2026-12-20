# CHURNSCOPE

### Intelligent Customer Churn Prediction & Business Decision Support System

## Project Overview

CHURNSCOPE is an end-to-end machine learning system designed to predict customer churn in the telecommunications industry. It analyzes customer demographics, subscription services, contract information and billing details to identify customers who may discontinue their services.

The system provides churn predictions, probability estimates, feature importance analysis and practical customer retention recommendations.

## Objectives

- Understand customer churn patterns through exploratory data analysis.
- Clean and preprocess customer data.
- Develop and compare classification models.
- Evaluate model performance using appropriate metrics.
- Identify important predictive features.
- Provide a working customer churn prediction interface.

## Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn

- Total records: 7,043
- Original columns: 21
- Model input features: 19
- Target variable: Churn
- Positive class: 1 — Churned
- Negative class: 0 — Retained

The dataset is used for educational and assessment purposes. Its redistribution and usage remain subject to the original dataset terms.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Jupyter Notebook

## Machine Learning Workflow

1. Dataset understanding and quality inspection.
2. Data cleaning and preprocessing.
3. Exploratory data analysis.
4. Feature engineering, encoding and scaling.
5. Stratified training and testing split.
6. Model training and comparison.
7. Model evaluation and feature importance.
8. Prediction interface and business recommendations.

## Data Preprocessing

- Inspected missing values, duplicate records and inconsistent categories.
- Converted TotalCharges into numerical format.
- Handled missing TotalCharges values for zero-tenure customers.
- Encoded the target variable.
- Excluded customerID from model inputs.
- Applied one-hot encoding and numerical scaling through a reusable preprocessing pipeline.

## Model Development

The following classification algorithms were evaluated:

- Logistic Regression
- Random Forest
- Gradient Boosting

A Dummy Classifier was also used as a baseline.

An 80:20 stratified train-test split and five-fold stratified cross-validation were used for model development.

The optimized Gradient Boosting classifier using original input features was selected based on cross-validation ROC-AUC.

## Model Evaluation

The final model was evaluated on 1,409 held-out customer records at the standard classification threshold of 0.50.

| Metric | Result |
|---|---:|
| Accuracy | 80.62% |
| Precision | 67.00% |
| Recall | 53.21% |
| F1-score | 59.31% |
| ROC-AUC | 84.77% |

### Confusion Matrix

| Actual / Predicted | Retained | Churned |
|---|---:|---:|
| Retained | 937 | 98 |
| Churned | 175 | 199 |

False positives may result in unnecessary customer outreach, while false negatives represent missed opportunities to identify potential churners.

## Feature Importance

Permutation importance was used to identify influential customer attributes.

| Feature | Importance |
|---|---:|
| Contract | 0.071894 |
| Tenure | 0.047351 |
| Internet Service | 0.009936 |
| Monthly Charges | 0.007548 |
| Online Security | 0.006738 |

Contract type and customer tenure were the two most important predictive attributes.

## Prediction Interface

The Streamlit application allows users to enter customer attributes and receive:

- Predicted churn classification.
- Model-estimated churn probability.
- Customer risk assessment.
- Retention recommendations.

The application includes input validation, error handling and a responsible-use disclaimer. Its configured decision threshold may differ from the standard threshold used in the evaluation table above.

## Project Structure

```text
CHURNSCOPE/
├── data/
├── notebooks/
├── src/
├── models/
├── reports/
├── .streamlit/
├── app.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/yashpardeshi5514/CHURNSCOPE.git
cd CHURNSCOPE
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment on Windows

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Reproduce the Model

Download the original dataset and place it at:

```text
data/raw/telco_churn.csv
```

Run preprocessing:

```bash
python -m src.preprocessing
```

Run model training:

```bash
python -m src.train
```

Execute the model evaluation notebook to regenerate evaluation reports and deployment configuration.

## Business Recommendations

- Review flexible contract options.
- Improve customer onboarding and engagement.
- Monitor internet service quality.
- Review subscription pricing.
- Provide appropriate online security assistance.

Detailed findings are available in `reports/business_insights.md`.

## Limitations and Responsible AI

- The model is trained on historical telecommunications data.
- Recall indicates that some actual churners remain undetected.
- Cross-validation estimates may be optimistic following model selection.
- Exploratory analysis was conducted before the train-test split.
- Predictions may contain demographic bias.
- Predicted probabilities may be imperfectly calibrated.
- Feature importance and correlation do not establish causation.
- Predictions and recommendations require human review.

## AI Assistance Disclosure

ChatGPT was used to assist with project planning, code generation, debugging and documentation. AI-assisted code and recommendations require review, testing and understanding before submission.

## Demonstration Video

Video link: [Add Google Drive or YouTube Unlisted link]

