# CHURNSCOPE

## Intelligent Customer Churn Prediction
## & Business Decision Support System

CHURNSCOPE is an end-to-end machine learning
application that predicts customer churn, explains
prediction factors, and provides actionable customer
retention recommendations.

## Project Objectives

- Analyze customer behavior and churn patterns.
- Build and compare classification models.
- Predict individual customer churn risk.
- Explain predictions using Explainable AI.
- Support business retention decisions.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- SHAP
- Streamlit

## Installation

pip install -r requirements.txt

## Run Application

python -m streamlit run app.py

## Data Preprocessing

CHURNSCOPE implements a reproducible data cleaning
and validation workflow.

### Cleaning Operations

- Removal of unnecessary whitespace.
- Numerical conversion of TotalCharges.
- Conditional zero imputation for zero-tenure customers.
- Exact duplicate removal.
- Numerical and categorical validation.
- Service consistency validation.
- Binary target encoding.

### Run Preprocessing

python -m src.preprocessing

### Run Automated Tests

python -m pytest tests/test_preprocessing.py -v

### Data Leakage Prevention

Statistical preprocessing, categorical encoding and
feature scaling will be fitted exclusively on training
data during model development.

## Exploratory Data Analysis

CHURNSCOPE performs comprehensive exploratory
analysis to identify customer churn patterns
and business retention opportunities.

### Analysis Areas

- Customer churn distribution
- Contract duration analysis
- Customer tenure segmentation
- Subscription charges
- Payment behavior
- Internet service subscriptions
- Technical support and online security
- Customer demographics
- Multi-feature customer segmentation
- Numerical feature correlation
- Monthly subscription revenue exposure

### EDA Deliverables

- 17 high-resolution analytical visualizations
- Exported statistical summaries
- Customer segmentation reports
- Automatically generated business insights
- Machine-readable JSON analysis reports

### Output Locations

- notebooks/03_exploratory_data_analysis.ipynb
- reports/figures/
- reports/eda/

### Responsible Interpretation

All findings represent observed statistical
associations and should not be interpreted
as causal relationships.

## Feature Engineering

CHURNSCOPE generates ten additional
business-oriented customer features representing:

- Customer subscription lifecycle
- Service adoption
- Technical support
- Online security
- Contract preferences
- Payment behavior
- Historical spending
- Internet subscriptions
- Streaming subscriptions
- Early customer lifecycle

### Machine Learning Pipeline

The project implements a reusable Scikit-learn
pipeline consisting of:

1. Custom feature engineering transformer.
2. Numerical and categorical imputation.
3. StandardScaler for continuous features.
4. OneHotEncoder for categorical features.
5. Machine learning classifier.

### Dataset Splitting

- Training dataset: 80%
- Testing dataset: 20%
- Stratified sampling
- Random seed: 42

### Data Leakage Prevention

All learned preprocessing transformations are
fitted exclusively on training data.

Customer identifiers and target-derived
attributes are excluded from model inputs.

### Feature Engineering Evaluation

Baseline and engineered feature configurations
will be compared using cross-validation.

### Automated Testing

Run all project tests:

python -m pytest tests/ -v

## Machine Learning Model Training

CHURNSCOPE evaluates multiple classification
algorithms for customer churn prediction.

### Models Evaluated

- Dummy Classifier
- Logistic Regression
- Random Forest
- Gradient Boosting

### Experimental Methodology

- Stratified 80:20 train-test split
- Five-fold stratified cross-validation
- Original vs engineered feature comparison
- Class imbalance handling
- Randomized hyperparameter optimization
- Overfitting analysis

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision

ROC-AUC is used as the primary model selection
metric.

### Reproduce Model Training

python -m src.train

### Saved Model

models/churnscope_model.joblib

### Model Metadata

models/model_metadata.json

### Training Reports

reports/training/

The serialized model includes preprocessing
and the trained classifier.

Feature engineering is included when selected
by the cross-validation experiments.

The independent testing dataset is reserved
for final model evaluation.

### Security Note

Only load trusted Joblib model artifacts.
Serialized Python objects may execute code
when loaded.

## Project Status

Under Development

## Developer

Yash Pardeshi