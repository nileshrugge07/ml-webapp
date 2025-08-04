import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, r2_score
import warnings

# Classification models
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier

# Regression models
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor,
    AdaBoostRegressor, ExtraTreesRegressor
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")


def auto_ml_score(file_path):
    # Load dataset
    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
    elif file_path.endswith('.xlsx'):
        df = pd.read_excel(file_path)
    elif file_path.endswith('.json'):
        df = pd.read_json(file_path)
    else:
        raise ValueError("Unsupported file format")

    # Clean dataset
    df = df.dropna(axis=1, how='all').dropna(axis=0, how='all')
    if df.shape[1] < 2:
        raise ValueError("Dataset must have at least one feature column and one target column.")

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    # Encode categorical features
    for col in X.select_dtypes(include=['object']).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    # Encode target if classification
    if y.dtype == 'object':
        y = LabelEncoder().fit_transform(y.astype(str))
        task = 'classification'
    elif len(np.unique(y)) <= 10:
        task = 'classification'
    else:
        task = 'regression'

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Model lists
    classification_models = [
        ("Logistic Regression", LogisticRegression()),
        ("Naive Bayes", GaussianNB()),
        ("Decision Tree", DecisionTreeClassifier()),
        ("Random Forest", RandomForestClassifier()),
        ("Gradient Boosting", GradientBoostingClassifier()),
        ("AdaBoost", AdaBoostClassifier()),
        ("Extra Trees", ExtraTreesClassifier()),
        ("K-Nearest Neighbors", KNeighborsClassifier()),
        ("Support Vector Machine", SVC()),
        ("Quadratic Discriminant Analysis", QuadraticDiscriminantAnalysis()),
        ("SGD Classifier", SGDClassifier()),
        ("MLP Neural Network", MLPClassifier()),
    ]

    regression_models = [
        ("Linear Regression", LinearRegression()),
        ("Ridge Regression", Ridge()),
        ("Lasso Regression", Lasso()),
        ("ElasticNet Regression", ElasticNet()),
        ("Bayesian Ridge", BayesianRidge()),
        ("Decision Tree Regressor", DecisionTreeRegressor()),
        ("Random Forest Regressor", RandomForestRegressor()),
        ("Gradient Boosting Regressor", GradientBoostingRegressor()),
        ("AdaBoost Regressor", AdaBoostRegressor()),
        ("Extra Trees Regressor", ExtraTreesRegressor()),
        ("Support Vector Regressor", SVR()),
        ("K-Nearest Neighbors Regressor", KNeighborsRegressor()),
        ("MLP Neural Network Regressor", MLPRegressor()),
    ]

    models = classification_models if task == 'classification' else regression_models

    results = []

    for name, model in models:
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred) if task == 'classification' else r2_score(y_test, y_pred)
            results.append({'model': name, 'score': round(score, 4)})
        except Exception as e:
            results.append({'model': name, 'score': None, 'error': str(e)})

    # Sort models by score (descending)
    results = sorted(
        [r for r in results if r['score'] is not None],
        key=lambda x: x['score'],
        reverse=True
    )

    return {
        'task': task,
        'results': results
    }
