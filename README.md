# Student Placement Prediction Using Machine Learning

This project uses Machine Learning to predict whether a student is likely to get placed or not based on academic performance, technical skills, communication skills, and other factors.

## Dataset

- Total Rows: 10,000
- Total Columns: 10
- Target Column: `placement_package_lpa`
- Target Type: Binary Classification
- Not Placed: `0`
- Placed: `1`

## Features

- Age
- Gender
- CGPA
- Internships
- Projects
- Technical Skills Score
- Communication Score

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Machine Learning Concepts

- Exploratory Data Analysis (EDA)
- Feature Selection
- Target Variable Creation
- Missing Value Imputation
- Train-Test Split
- ColumnTransformer
- Pipeline
- OneHotEncoder
- StandardScaler
- Logistic Regression
- Random Forest Classifier
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- GridSearchCV
- Hyperparameter Tuning
- 5-Fold Cross-Validation
- F1 Score Optimization
- Confusion Matrix
- Classification Report
- Model Evaluation
- Probability Prediction
- User Input-Based Prediction

## Algorithms Used

1. Logistic Regression
2. Random Forest Classifier
3. Support Vector Classifier (SVC)
4. K-Nearest Neighbors (KNN)

## Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## How to Run

1. Clone this repository.
2. Install the required libraries:

   `pip install -r requirements.txt`

3. Run the Python script:

   `python student_placement.py`

4. Enter student details to get a placement prediction.

## Objective

To build an end-to-end Machine Learning classification project that predicts student placement outcomes using academic and skill-based features. The project focuses on data preprocessing, machine learning pipelines, multiple classification algorithms, hyperparameter tuning, and model evaluation.

**Note:** This project uses a synthetic dataset for educational and practice purposes. Predictions are estimates and do not guarantee actual placement outcomes.
