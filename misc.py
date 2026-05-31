"""
misc.py - Generic utility functions for ML pipeline.
Used by both train.py (DecisionTreeRegressor) and train2.py (KernelRidge).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error


def load_data():
    """
    Load the Boston Housing dataset from the original CMU source.
    Returns a DataFrame with features and target column 'MEDV'.
    """
    data_url = "http://lib.stat.cmu.edu/datasets/boston"
    raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)

    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]

    feature_names = [
        'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE',
        'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT'
    ]

    df = pd.DataFrame(data, columns=feature_names)
    df['MEDV'] = target
    return df


def preprocess_data(df, target_col='MEDV', test_size=0.2, random_state=42, scale=True):
    """
    Split the DataFrame into train/test sets and optionally scale features.

    Parameters:
        df          : Input DataFrame
        target_col  : Name of the target column
        test_size   : Fraction of data used for testing
        random_state: Seed for reproducibility
        scale       : Whether to apply StandardScaler to features

    Returns:
        X_train, X_test, y_train, y_test, scaler (None if scale=False)
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler


def train_model(model, X_train, y_train):
    """
    Fit a scikit-learn compatible model on training data.

    Parameters:
        model  : An instantiated scikit-learn estimator
        X_train: Training features
        y_train: Training targets

    Returns:
        Trained model
    """
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained model on the test set using MSE.

    Parameters:
        model : Trained scikit-learn estimator
        X_test: Test features
        y_test: True test targets

    Returns:
        mse (float): Mean Squared Error on the test set
    """
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    return mse


def cross_validate_model(model, X, y, cv=5, scoring='neg_mean_squared_error'):
    """
    Perform k-fold cross-validation and return the average MSE.

    Parameters:
        model  : A scikit-learn estimator
        X      : Feature matrix
        y      : Target vector
        cv     : Number of folds
        scoring: Scoring metric (default: neg_mean_squared_error)

    Returns:
        avg_mse (float): Average MSE across all folds
    """
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
    avg_mse = -scores.mean()   # scores are negative by sklearn convention
    return avg_mse


def display_results(model_name, test_mse, cv_mse=None):
    """
    Print a formatted summary of model performance.

    Parameters:
        model_name: Name/label of the model
        test_mse  : MSE on the hold-out test set
        cv_mse    : Average cross-validation MSE (optional)
    """
    print("=" * 45)
    print(f"  Model      : {model_name}")
    print(f"  Test MSE   : {test_mse:.4f}")
    if cv_mse is not None:
        print(f"  CV MSE (5-fold avg): {cv_mse:.4f}")
    print("=" * 45)
