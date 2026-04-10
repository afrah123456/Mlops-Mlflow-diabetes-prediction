# Diabetes Prediction with MLflow Experiment Tracking - MLOps Lab6

## Project Description
An ML experiment tracking system using MLflow to train, compare, and track multiple regression models for diabetes progression prediction. The project demonstrates systematic model comparison and experiment management.

## My Modifications
Instead of basic MLflow tracking, I created:
- **Multi-model comparison** - Trained 3 different algorithms (Ridge Regression, Random Forest, SVR)
- **Comprehensive metric tracking** - RMSE, MAE, R² score for each model
- **Automated experiment logging** - Parameters, metrics, and models saved automatically
- **Built-in diabetes dataset** - 442 patient samples with 10 health features
- **Model performance comparison** - Side-by-side analysis in MLflow UI

## Technologies Used
- **MLflow** - Experiment tracking and model management
- **Scikit-learn** - Machine learning algorithms
- **Pandas** - Data manipulation
- **XGBoost** - Gradient boosting (optional)
- **Matplotlib** - Visualization
- **Python** - Core programming

## Models Trained

### 1. Ridge Regression
- Linear regression with L2 regularization
- Parameters: alpha=1.0
- Fast training, interpretable results

### 2. Random Forest Regressor
- Ensemble of decision trees
- Parameters: n_estimators=100, max_depth=10
- Handles non-linear relationships

### 3. Support Vector Regression (SVR)
- Kernel-based regression
- Parameters: kernel='rbf', C=1.0
- Effective for complex patterns

## Dataset
- **Source**: Scikit-learn built-in diabetes dataset
- **Samples**: 442 patients
- **Features**: 10 (age, sex, BMI, blood pressure, 6 blood serum measurements)
- **Target**: Diabetes progression measure (quantitative)
- **Split**: 80% train, 20% test

## Experiment Results

All experiments tracked in MLflow with:
- Model parameters logged
- Performance metrics (RMSE, MAE, R²)
- Model artifacts saved
- Side-by-side comparison available

## Key Features
- Multiple model comparison  
- Automated experiment tracking  
- Parameter and metric logging  
- Model versioning and storage  
- Interactive MLflow UI  
- Reproducible experiments  

## Screenshots
Experiment tracking screenshots in `output/` folder showing:
- MLflow experiment dashboard
- Model comparison view
- Detailed metrics and parameters for a model

## Author
Afrah Fathima

## Course
MLOps (IE-7374) - Lab6