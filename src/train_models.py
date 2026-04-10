"""
MLflow Experiment Tracking - Diabetes Prediction
Train multiple models and track with MLflow
"""
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Set MLflow tracking URI
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("diabetes-prediction-comparison")


def load_and_prepare_data():
    """Load and prepare diabetes dataset"""
    print("Loading diabetes dataset...")
    diabetes = load_diabetes()

    X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
    y = diabetes.target

    print(f"Dataset shape: {X.shape}")
    print(f"Target range: {y.min():.2f} to {y.max():.2f}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


def evaluate_model(y_true, y_pred):
    """Calculate regression metrics"""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2_score': r2
    }


def train_ridge_regression(X_train, X_test, y_train, y_test):
    """Train Ridge Regression model"""
    print("\n=== Training Ridge Regression ===")

    with mlflow.start_run(run_name="Ridge_Regression"):
        # Log parameters
        alpha = 1.0
        mlflow.log_param("model_type", "Ridge Regression")
        mlflow.log_param("alpha", alpha)

        # Train model
        model = Ridge(alpha=alpha)
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Evaluate
        metrics = evaluate_model(y_test, y_pred)

        # Log metrics
        mlflow.log_metric("mse", metrics['mse'])
        mlflow.log_metric("rmse", metrics['rmse'])
        mlflow.log_metric("mae", metrics['mae'])
        mlflow.log_metric("r2_score", metrics['r2_score'])

        # Log model
        mlflow.sklearn.log_model(model, "model")

        print(f"RMSE: {metrics['rmse']:.2f}")
        print(f"R² Score: {metrics['r2_score']:.4f}")

        return metrics


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest model"""
    print("\n=== Training Random Forest ===")

    with mlflow.start_run(run_name="Random_Forest"):
        # Log parameters
        n_estimators = 100
        max_depth = 10
        mlflow.log_param("model_type", "Random Forest")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        # Train model
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Evaluate
        metrics = evaluate_model(y_test, y_pred)

        # Log metrics
        mlflow.log_metric("mse", metrics['mse'])
        mlflow.log_metric("rmse", metrics['rmse'])
        mlflow.log_metric("mae", metrics['mae'])
        mlflow.log_metric("r2_score", metrics['r2_score'])

        # Log model
        mlflow.sklearn.log_model(model, "model")

        print(f"RMSE: {metrics['rmse']:.2f}")
        print(f"R² Score: {metrics['r2_score']:.4f}")

        return metrics


def train_svr(X_train, X_test, y_train, y_test):
    """Train Support Vector Regression model"""
    print("\n=== Training SVR ===")

    with mlflow.start_run(run_name="Support_Vector_Regression"):
        # Log parameters
        kernel = 'rbf'
        C = 1.0
        mlflow.log_param("model_type", "SVR")
        mlflow.log_param("kernel", kernel)
        mlflow.log_param("C", C)

        # Train model
        model = SVR(kernel=kernel, C=C)
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Evaluate
        metrics = evaluate_model(y_test, y_pred)

        # Log metrics
        mlflow.log_metric("mse", metrics['mse'])
        mlflow.log_metric("rmse", metrics['rmse'])
        mlflow.log_metric("mae", metrics['mae'])
        mlflow.log_metric("r2_score", metrics['r2_score'])

        # Log model
        mlflow.sklearn.log_model(model, "model")

        print(f"RMSE: {metrics['rmse']:.2f}")
        print(f"R² Score: {metrics['r2_score']:.4f}")

        return metrics


def main():
    """Main function to train all models"""
    print("=" * 50)
    print("MLflow Diabetes Prediction Experiment")
    print("=" * 50)

    # Load data
    X_train, X_test, y_train, y_test = load_and_prepare_data()

    # Train all models
    results = {}
    results['ridge'] = train_ridge_regression(X_train, X_test, y_train, y_test)
    results['random_forest'] = train_random_forest(X_train, X_test, y_train, y_test)
    results['svr'] = train_svr(X_train, X_test, y_train, y_test)

    # Print comparison
    print("\n" + "=" * 50)
    print("MODEL COMPARISON")
    print("=" * 50)
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}:")
        print(f"  RMSE: {metrics['rmse']:.2f}")
        print(f"  MAE: {metrics['mae']:.2f}")
        print(f"  R² Score: {metrics['r2_score']:.4f}")

    print("\n All experiments tracked in MLflow!")
    print(" View results at: http://127.0.0.1:5000")


if __name__ == "__main__":
    main()