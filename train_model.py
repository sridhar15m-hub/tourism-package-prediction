# Tourism Package Prediction
# Model Building with MLflow Experiment Tracking

import os
import json
import joblib
import mlflow
import pandas as pd

# Display training environment versions

import sys
import sklearn
import pandas
import numpy
import joblib

print("Python version:", sys.version)
print("scikit-learn version:", sklearn.__version__)
print("pandas version:", pandas.__version__)
print("numpy version:", numpy.__version__)
print("joblib version:", joblib.__version__)


from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. Load train and test datasets
# --------------------------------------------------

train_data = pd.read_csv("processed_data/train.csv")
test_data = pd.read_csv("processed_data/test.csv")

print("Training Dataset:", train_data.shape)
print("Testing Dataset:", test_data.shape)


# --------------------------------------------------
# 2. Separate features and target
# --------------------------------------------------

X_train = train_data.drop("ProdTaken", axis=1)
y_train = train_data["ProdTaken"]

X_test = test_data.drop("ProdTaken", axis=1)
y_test = test_data["ProdTaken"]


# --------------------------------------------------
# 3. Define preprocessing
# --------------------------------------------------

numerical_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# --------------------------------------------------
# 4. Define Random Forest model
# --------------------------------------------------

rf_model = RandomForestClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=1
)

model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", rf_model)
])


# --------------------------------------------------
# 5. Define hyperparameter grid
# --------------------------------------------------

param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [6, None],
    "classifier__min_samples_leaf": [1, 3]
}

grid_search = GridSearchCV(
    estimator=model_pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=3,
    n_jobs=-1,
    verbose=1
)


# --------------------------------------------------
# 6. Configure MLflow
# --------------------------------------------------

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Tourism_Package_Prediction")

os.makedirs("model", exist_ok=True)
os.makedirs("reports", exist_ok=True)


# --------------------------------------------------
# 7. Train and track model
# --------------------------------------------------

with mlflow.start_run(run_name="Random_Forest_GridSearch"):

    # Train and tune model
    grid_search.fit(X_train, y_train)

    # Retrieve best model
    best_model = grid_search.best_estimator_

    # Log all candidate parameters and CV scores
    cv_results = pd.DataFrame(grid_search.cv_results_)

    cv_results.to_csv(
        "reports/grid_search_results.csv",
        index=False
    )

    mlflow.log_artifact("reports/grid_search_results.csv")

    # Log search space
    for param, values in param_grid.items():
        mlflow.log_param(
            "search_" + param,
            str(values)
        )

    # Log best parameters
    mlflow.log_params(grid_search.best_params_)

    # Log best cross-validation score
    mlflow.log_metric(
        "best_cv_f1",
        grid_search.best_score_
    )

    # Generate predictions
    y_pred = best_model.predict(X_test)

    y_prob = best_model.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "test_recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "test_f1": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "test_roc_auc": roc_auc_score(y_test, y_prob)
    }

    # Log evaluation metrics
    mlflow.log_metrics(metrics)

    # Save evaluation results
    with open("reports/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    mlflow.log_artifact("reports/metrics.json")

    # Save best model
    joblib.dump(
        best_model,
        "model/best_model.pkl"
    )

    # Log model artifact
    mlflow.log_artifact("model/best_model.pkl")

    print("\nBest Hyperparameters:")
    print(grid_search.best_params_)

    print("\nBest Cross-Validation F1:")
    print(round(grid_search.best_score_, 4))

    print("\nModel Evaluation Results:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nBest model saved successfully!")
