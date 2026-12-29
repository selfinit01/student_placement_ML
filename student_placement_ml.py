
# ============================================================
# STUDENT PLACEMENT PREDICTION USING MACHINE LEARNING
# ============================================================

# 1. Import Required Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# ============================================================
# 2. Load and Understand the Dataset
# ============================================================

df = pd.read_csv("student_placement_10000.csv")

# Display the first five records
print("\nFirst Five Records:")
print(df.head())

# Display dataset dimensions
print("\nDataset Shape:", df.shape)

# Display column names, data types and non-null values
print("\nDataset Information:")
df.info()

# Check missing values in each column
print("\nMissing Values:")
print(df.isnull().sum())

# Check the distribution of placement categories
print("\nPlacement Status Distribution:")
print(df["placement_status"].value_counts())


# ============================================================
# 3. Exploratory Data Analysis (EDA)
# ============================================================

# Create three visualizations to understand the dataset

fig, ax = plt.subplots(1, 3, figsize=(18, 5))

# Visualization 1: Distribution of placement categories
sns.countplot(
    data=df,
    x="placement_status",
    color="red",
    ax=ax[0]
)

ax[0].set_title("Placement Status Distribution")
ax[0].set_xlabel("Placement Status")
ax[0].set_ylabel("Number of Students")


# Visualization 2: Relationship between CGPA and placement
sns.histplot(
    data=df,
    x="cgpa",
    hue="placement_status",
    kde=True,
    ax=ax[1]
)

ax[1].set_title("CGPA Distribution by Placement Status")
ax[1].set_xlabel("CGPA")


# Visualization 3: Compare technical skills across placement groups
sns.boxplot(
    data=df,
    x="placement_status",
    y="technical_skills_score",
    color="yellow",
    ax=ax[2]
)

ax[2].set_title("Technical Skills vs Placement Status")
ax[2].set_xlabel("Placement Status")
ax[2].set_ylabel("Technical Skills Score")

plt.tight_layout()
plt.show()


# ============================================================
# 4. Feature Selection and Target Creation
# ============================================================

# Remove columns that should not be used as model input
# student_id is an identifier.
# placement_status and placement_package_lpa are excluded
# to prevent target information from entering the features.

x = df.drop(
    columns=[
        "student_id",
        "placement_status",
        "placement_package_lpa"
    ]
)

# Create a binary target variable:
# 0 = Not Placed
# 1 = Placed

y = (df["placement_package_lpa"] > 0).astype(int)


# ============================================================
# 5. Identify Numerical and Categorical Features
# ============================================================

# Numerical features contain measurable numeric values.
numerical_feature = x.select_dtypes(
    include=np.number
).columns.tolist()

# Categorical features contain text-based categories.
categorical_features = x.select_dtypes(
    include="object"
).columns.tolist()

print("\nNumerical Features:", numerical_feature)
print("Categorical Features:", categorical_features)


# ============================================================
# 6. Split Data into Training and Testing Sets
# ============================================================

# Training data is used to train and tune the models.
# Testing data is reserved for final model evaluation.
# Stratify maintains the original target-class proportions.

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ============================================================
# 7. Create Preprocessing Pipelines
# ============================================================

# Numerical preprocessing:
# 1. Replace missing values using the selected strategy.
# 2. Standardize numerical features.

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer()),
    ("scaler", StandardScaler())
])


# Categorical preprocessing:
# 1. Replace missing values.
# 2. Convert categories into numerical representations.

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer()),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# ============================================================
# 8. Combine Preprocessing Using ColumnTransformer
# ============================================================

# Apply numerical preprocessing to numerical columns.
# Apply categorical preprocessing to categorical columns.

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numerical_feature),
    ("cat", categorical_pipeline, categorical_features)
])


# ============================================================
# 9. Build the Classification Pipeline
# ============================================================

# Combine data preprocessing and classification into one workflow.

classification_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000))
])


# ============================================================
# 10. Define Hyperparameter Search Space
# ============================================================

# GridSearchCV tests different algorithms and their
# hyperparameter combinations using cross-validation.

classification_grid = [

    # Logistic Regression
    {
        "preprocessor__num__imputer__strategy": ["mean", "median"],
        "preprocessor__cat__imputer__strategy": [
            "most_frequent", "constant"
        ],
        "classifier": [LogisticRegression(max_iter=2000)],
        "classifier__C": [0.1, 1, 10]
    },

    # Random Forest Classifier
    {
        "preprocessor__num__imputer__strategy": ["mean", "median"],
        "preprocessor__cat__imputer__strategy": [
            "most_frequent", "constant"
        ],
        "classifier": [RandomForestClassifier(random_state=42)],
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 10, 20]
    },

    # Support Vector Classifier
    # CalibratedClassifierCV enables probability predictions
    # without using the deprecated SVC(probability=True).

    {
        "preprocessor__num__imputer__strategy": ["mean", "median"],
        "preprocessor__cat__imputer__strategy": [
            "most_frequent", "constant"
        ],
        "classifier": [
            CalibratedClassifierCV(
                estimator=SVC(),
                method="sigmoid",
                cv=3
            )
        ],
        "classifier__estimator__C": [0.1, 1, 10],
        "classifier__estimator__kernel": ["linear", "rbf"]
    },

    # K-Nearest Neighbors Classifier
    {
        "preprocessor__num__imputer__strategy": ["mean", "median"],
        "preprocessor__cat__imputer__strategy": [
            "most_frequent", "constant"
        ],
        "classifier": [KNeighborsClassifier()],
        "classifier__n_neighbors": [3, 5, 7]
    }
]


# ============================================================
# 11. Hyperparameter Tuning Using GridSearchCV
# ============================================================

classification_research = GridSearchCV(
    estimator=classification_pipeline,
    param_grid=classification_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

# Train and evaluate all parameter combinations.
classification_research.fit(x_train, y_train)


# ============================================================
# 12. Select the Best Performing Model
# ============================================================

best_classifier = classification_research.best_estimator_

print("\nBest Parameters:")
print(classification_research.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(classification_research.best_score_)

print("\nSelected Model:")
print(best_classifier)


# ============================================================
# 13. Make Predictions on Unseen Test Data
# ============================================================

y_pred = best_classifier.predict(x_test)


# ============================================================
# 14. Evaluate Classification Performance
# ============================================================

print("\nModel Evaluation Results")

print(
    "Accuracy:",
    accuracy_score(y_test, y_pred)
)

print(
    "Precision:",
    precision_score(y_test, y_pred, zero_division=0)
)

print(
    "Recall:",
    recall_score(y_test, y_pred, zero_division=0)
)

print(
    "F1 Score:",
    f1_score(y_test, y_pred, zero_division=0)
)

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# ============================================================
# 15. Visualize the Confusion Matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Placed", "Placed"],
    yticklabels=["Not Placed", "Placed"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Student Placement Prediction - Confusion Matrix")
plt.tight_layout()
plt.show()


# ============================================================
# 16. Predict Placement for a New Student
# ============================================================

print("\nEnter Student Details for Placement Prediction")

age = float(input("Age: "))
gender = input("Gender: ")
cgpa = float(input("CGPA: "))
internships = float(input("Internships: "))
projects = float(input("Projects: "))
technical_skills_score = float(input("Technical Skills Score: "))
communication_score = float(input("Communication Score: "))


# Convert user input into a DataFrame.
# Column names must match the training dataset.

user_data = pd.DataFrame([{
    "age": age,
    "gender": gender,
    "cgpa": cgpa,
    "internships": internships,
    "projects": projects,
    "technical_skills_score": technical_skills_score,
    "communication_score": communication_score
}])


# Predict the placement category.
prediction = best_classifier.predict(user_data)[0]

# Calculate the estimated probability of placement.
probability = best_classifier.predict_proba(user_data)[0][1] * 100


# Display the final prediction.

if prediction == 1:
    print("\nPrediction: Student is likely to get placed.")
else:
    print("\nPrediction: Student is unlikely to get placed.")

print(f"Estimated Placement Probability: {probability:.2f}%")
