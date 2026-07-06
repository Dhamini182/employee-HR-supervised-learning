Employee HR Records Analysis using Supervised Machine Learning

Project Overview

This project demonstrates the complete implementation of supervised machine learning techniques using the Employee HR Records dataset. The project covers data preprocessing, feature engineering, regression analysis, classification, model evaluation, regularization, and statistical validation.

The implementation follows a structured machine learning workflow beginning with data preparation and ending with model comparison and performance analysis.



Dataset

**Dataset Name:** Employee HR Records

The dataset contains employee information including demographic details, department information, job titles, employment status, performance ratings, satisfaction scores, hiring dates, and annual salary.

The target variable for regression is **Annual Salary**, while a binary target variable is created for classification by comparing salary values with the median salary.



Project Objectives

The objectives of this project are:

- Load and inspect the cleaned dataset.
- Perform feature engineering and preprocessing.
- Convert categorical variables into numerical features.
- Split the dataset into training and testing sets without data leakage.
- Standardize the numerical features.
- Build a Linear Regression model.
- Compare Linear Regression with Ridge Regression.
- Build a Logistic Regression classifier.
- Evaluate classification performance using multiple evaluation metrics.
- Perform decision threshold sensitivity analysis.
- Compare regularized and baseline Logistic Regression models.
- Estimate confidence intervals using Bootstrap sampling.



Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib



Libraries Used

python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    roc_auc_score
)

Task 1 – Data Loading

The cleaned dataset was loaded into a Pandas DataFrame using the read_csv() function. The first few rows, column names, and dataset information were displayed to verify that the dataset had been loaded correctly.

Task 2 – Data Preprocessing

The following preprocessing steps were performed:

Removed unnecessary identifier columns:
Employee ID
Full Name
Converted the Hire Date column into datetime format.
Extracted the Hire Year from the Hire Date column.
Removed the original Hire Date column.
Applied One-Hot Encoding to the following categorical variables:
Gender
Department
Job Title
Employment Status
Created the feature matrix by removing the target variable.
Selected Annual Salary as the regression target.
Created a binary classification target by comparing salary values with the median salary.

Employees earning above the median salary were assigned class 1, while the remaining employees were assigned class 0.

Task 3 – Train-Test Split and Feature Scaling

The dataset was divided into training and testing sets using an 80:20 ratio.

Random State used:

42

Feature scaling was performed using StandardScaler.

The scaler was fitted only on the training data before transforming both training and testing datasets. This prevents data leakage during model development.

Regression Models
Linear Regression

A Linear Regression model was trained using the standardized training dataset.

The model was evaluated using:

Mean Squared Error (MSE)
R² Score

Model coefficients were examined to determine the influence of each feature on Annual Salary prediction.

Ridge Regression

A Ridge Regression model was implemented using:

alpha = 1.0

The model was trained using the same standardized dataset.

Performance was evaluated using:

Mean Squared Error
R² Score

The results were compared with the Linear Regression model to observe the effect of L2 regularization.

Classification Models
Logistic Regression

A Logistic Regression classifier was trained to predict whether an employee's salary is above or below the median salary.

The model was evaluated using:

Accuracy
Precision
Recall
F1 Score
Confusion Matrix
Classification Report
ROC Curve
Area Under Curve (AUC)
Decision Threshold Sensitivity

The default prediction threshold of 0.50 was modified to evaluate the effect on classification performance.

The following thresholds were tested:

0.30
0.40
0.50
0.60
0.70

For each threshold, the following metrics were calculated:

Precision
Recall
F1 Score

The threshold with the highest F1 Score was selected as the optimal decision threshold.

Regularization Experiment

A second Logistic Regression model was trained using stronger L2 regularization.

Parameters used:

Baseline Model

C = 1.0
Regularized Model

C = 0.01

Both models were compared using:

Precision
Recall
AUC Score

This comparison demonstrates the impact of stronger regularization on model performance.

Bootstrap Confidence Interval

Bootstrap resampling was performed to estimate the confidence interval for the difference between the AUC scores of the two Logistic Regression models.

Number of bootstrap samples:

500

The following statistics were calculated:

Mean AUC Difference
2.5 Percentile
97.5 Percentile

The confidence interval was used to determine whether the observed difference between the two models was statistically meaningful.

Model Evaluation Metrics
Regression
Mean Squared Error (MSE)
R² Score
Classification
Accuracy
Precision
Recall
F1 Score
ROC Curve
Area Under Curve (AUC)
Confusion Matrix
Classification Report
Conclusion

This project successfully demonstrates the complete supervised machine learning workflow using an Employee HR Records dataset.

The dataset was cleaned, preprocessed, and transformed into a machine learning-ready format before training both regression and classification models.

Linear Regression and Ridge Regression were developed for salary prediction, while Logistic Regression was implemented for binary salary classification.

Model performance was evaluated using appropriate regression and classification metrics. Decision threshold analysis and Logistic Regression regularization were performed to improve classification performance. Finally, Bootstrap sampling was used to estimate the confidence interval of the AUC difference between the classification models.

The project provides a practical understanding of data preprocessing, feature engineering, regression analysis, classification techniques, model evaluation, regularization, and statistical validation using Python and Scikit-learn.
