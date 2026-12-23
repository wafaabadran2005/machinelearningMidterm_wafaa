import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.datasets import load_breast_cancer, load_iris


# ============================================================
# QUESTION 1: Data preprocessing and feature engineering (8 Marks)
# ============================================================

print("=" * 65)
print("QUESTION 1: DATA PREPROCESSING AND FEATURE ENGINEERING")
print("=" * 65)

data = {
    "Age": [22, 25, np.nan, 35, 40, 28, 50, 45, 30, np.nan],
    "Salary": [2500, 3000, 4000, np.nan, 6000, 3500, 8000, 7500, 4200, 5000],
    "Experience": [1, 2, 3, 8, 12, 4, 20, 15, 5, 7],
    "Purchased": [0, 0, 0, 1, 1, 0, 1, 1, 0, 1],
}
df = pd.DataFrame(data)

# 1. Identify all missing values
print("\n1. Missing values per column:")
print(df.isnull().sum())
print("\nRows containing missing values:")
print(df[df.isnull().any(axis=1)])

# 2. Replace missing numerical values using the median
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Salary"] = df["Salary"].fillna(df["Salary"].median())
print("\n2. Dataset after median imputation:")
print(df)

# 3. Detect outliers using the IQR method (excluding binary target Purchased)
print("\n3. Outlier detection using IQR:")
for col in ["Age", "Salary", "Experience"]:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = df[(df[col] < lower) | (df[col] > upper)][col].tolist()
    print(f" - {col}: Q1={q1}, Q3={q3}, IQR={iqr}, bounds=[{lower}, {upper}], outliers={outliers}")

# 5. Create Salary_Per_Experience before scaling Salary
df["Salary_Per_Experience"] = df["Salary"] / df["Experience"]

# 4. Normalize Age and Salary using MinMaxScaler
scaler_q1 = MinMaxScaler()
df[["Age", "Salary"]] = scaler_q1.fit_transform(df[["Age", "Salary"]])

print("\n4 & 5. Dataset after MinMaxScaler and Salary_Per_Experience:")
print(df)

# 6. Separate input features and target variable
X_q1 = df.drop(columns=["Purchased"])
y_q1 = df["Purchased"]
print("\n6. X_q1 shape:", X_q1.shape, "| y_q1 shape:", y_q1.shape)
print("\nInput features (X_q1):")
print(X_q1)
print("\nTarget variable (y_q1):")
print(y_q1)

# 7. Explain why preprocessing is important
q1_explanation = (
    "Data preprocessing is important because it handles missing values, detects outliers, "
    "and scales features to suitable ranges. This improves data quality and helps "
    "machine-learning algorithms perform more reliably. Feature engineering can also "
    "create useful information from existing features."
)
print("\n7. Why preprocessing is important:")
print(q1_explanation)


# ============================================================
# QUESTION 2: Compare three classification algorithms (10 Marks)
# ============================================================

print("\n" + "=" * 65)
print("QUESTION 2: COMPARE THREE CLASSIFICATION ALGORITHMS")
print("=" * 65)

# 1. Load Breast Cancer dataset
bc_q2 = load_breast_cancer()
X_q2, y_q2 = bc_q2.data, bc_q2.target
print("Class mapping:", dict(enumerate(map(str, bc_q2.target_names))))

# 2. Split 80% training and 20% testing
X_train_q2, X_test_q2, y_train_q2, y_test_q2 = train_test_split(
    X_q2, y_q2, test_size=0.20, random_state=42, stratify=y_q2
)

# 3 & 4. StandardScaler inside Pipeline (no data leakage) + 3 models
models_q2 = {
    "KNN (K=7)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=7)),
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(random_state=42)),
    ]),
    "Random Forest (100 trees)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]),
}

f1_q2 = {}
for name, pipe in models_q2.items():
    pipe.fit(X_train_q2, y_train_q2)
    preds = pipe.predict(X_test_q2)

    acc = accuracy_score(y_test_q2, preds)
    prec = precision_score(y_test_q2, preds, pos_label=1, zero_division=0)
    rec = recall_score(y_test_q2, preds, pos_label=1, zero_division=0)
    f1 = f1_score(y_test_q2, preds, pos_label=1, zero_division=0)
    f1_q2[name] = f1

    print(f"\n[{name}]")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test_q2, preds, labels=[0, 1]))

best_q2 = max(f1_q2, key=f1_q2.get)
print(f"\n7. Best model (Q2) based on F1-score: {best_q2} ({f1_q2[best_q2]:.4f})")


# ============================================================
# QUESTION 3: Hyperparameter tuning (8 Marks)
# ============================================================

print("\n" + "=" * 65)
print("QUESTION 3: HYPERPARAMETER TUNING (IRIS + RANDOM FOREST)")
print("=" * 65)

iris = load_iris()
X_iris, y_iris = iris.data, iris.target

# 1. Split into training and testing sets
X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(
    X_iris, y_iris, test_size=0.20, random_state=42, stratify=y_iris
)

# 2, 3 & 4. GridSearchCV with exact param_grid and 5-fold CV
param_grid = {
    "n_estimators": [50, 100, 150],
    "max_depth": [2, 3, 5, None],
    "min_samples_split": [2, 4, 6],
}

grid_q3 = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_q3.fit(X_train_iris, y_train_iris)

# 5. Display best parameters
print("\n5. Best parameters:", grid_q3.best_params_)
print(f"Best 5-fold CV accuracy: {grid_q3.best_score_:.4f}")

# 6. Evaluate final model on test set
best_iris = grid_q3.best_estimator_
preds_iris = best_iris.predict(X_test_iris)

print("\n6. Test set evaluation:")
print(f"Test Accuracy: {accuracy_score(y_test_iris, preds_iris):.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test_iris, preds_iris))
print("\nClassification Report:")
print(classification_report(
    y_test_iris, preds_iris, target_names=iris.target_names, zero_division=0
))

# 7. Explain difference between cross-validation and train-test split
q3_explanation = (
    "A train-test split divides the dataset once into training and testing sets. "
    "Cross-validation divides the training data into several folds and trains and "
    "validates the model multiple times, using a different fold for validation each "
    "time. Cross-validation provides a more reliable estimate of model performance, "
    "while the separate test set is kept for final evaluation."
)
print("\n7. Cross-validation vs. train-test split:")
print(q3_explanation)


# ============================================================
# QUESTION 4: Classification Models (10 Marks - Standalone)
# ============================================================

print("\n" + "=" * 65)
print("QUESTION 4: CLASSIFICATION MODELS (STANDALONE)")
print("=" * 65)

# 1. Load Breast Cancer dataset using Scikit-learn
bc_q4 = load_breast_cancer()
X_q4, y_q4 = bc_q4.data, bc_q4.target
print("Class mapping:", dict(enumerate(map(str, bc_q4.target_names))))

# 2. Divide into 80% training and 20% testing
X_train_q4, X_test_q4, y_train_q4, y_test_q4 = train_test_split(
    X_q4, y_q4, test_size=0.20, random_state=42, stratify=y_q4
)

# 3 & 4. Scaling without data leakage + three classification models
models_q4 = {
    "KNN (K=7)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=7)),
    ]),
    "Support Vector Machine": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(random_state=42)),
    ]),
    "Random Forest (100 estimators)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]),
}

summary_q4 = []
for name, pipe in models_q4.items():
    pipe.fit(X_train_q4, y_train_q4)
    preds = pipe.predict(X_test_q4)

    acc = accuracy_score(y_test_q4, preds)
    prec = precision_score(y_test_q4, preds, pos_label=1, zero_division=0)
    rec = recall_score(y_test_q4, preds, pos_label=1, zero_division=0)
    f1 = f1_score(y_test_q4, preds, pos_label=1, zero_division=0)

    summary_q4.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-score": round(f1, 4),
    })

    print(f"\n[{name}]")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(confusion_matrix(y_test_q4, preds, labels=[0, 1]))

# 7. Compare models and identify best one
df_q4 = pd.DataFrame(summary_q4).sort_values(by="F1-score", ascending=False)
print("\n7. Model comparison (Q4):")
print(df_q4.to_string(index=False))
best_q4_row = df_q4.iloc[0]
print(f"Best model (Q4): {best_q4_row['Model']} (F1-score = {best_q4_row['F1-score']:.4f})")