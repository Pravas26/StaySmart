# src/models.py

"""
ML models for Airbnb Dynamic Pricing Engine.
Supports:
 - Linear Regression
 - Random Forest Regressor
 - XGBoost Regressor (optional)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import yaml

try:
    import xgboost as xgb
    xgb_installed = True
except ImportError:
    xgb_installed = False

def load_params(path='params.yaml'):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def split_data(df, target_col='price', test_size=0.2, random_state=42):
    """
    Split numeric dataframe into X_train, X_test, y_train, y_test
    """
    df_numeric = df.select_dtypes(include=[np.number]).fillna(0)
    if target_col not in df_numeric.columns:
        raise ValueError(f"{target_col} not found in numeric columns")
    X = df_numeric.drop(target_col, axis=1)
    y = df_numeric[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def train_linear_regression(X_train, y_train, **kwargs):
    """Train Linear Regression with optional kwargs"""
    model = LinearRegression(**kwargs)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, **kwargs):
    """Train Random Forest Regressor with kwargs"""
    model = RandomForestRegressor(random_state=42, **kwargs)
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train, y_train, **kwargs):
    """Train XGBoost Regressor if installed"""
    if not xgb_installed:
        print("❌ XGBoost not installed. Install with 'pip install xgboost'")
        return None
    model = xgb.XGBRegressor(random_state=42, **kwargs)
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Compute RMSE"""
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    return rmse

# Quick run example
if __name__ == "__main__":
    params = load_params()
    data_path = params['data']['features_path']
    target_col = params['model']['target_col']

    if pd.io.common.file_exists(data_path):
        df = pd.read_csv(data_path)
        X_train, X_test, y_train, y_test = split_data(df, target_col=target_col)

        # Linear Regression
        lr_params = params['model'].get('linear_regression', {})
        lr_model = train_linear_regression(X_train, y_train, **lr_params)
        print("Linear Regression RMSE:", evaluate_model(lr_model, X_test, y_test))

        # Random Forest
        rf_params = params['model'].get('random_forest', {})
        rf_model = train_random_forest(X_train, y_train, **rf_params)
        print("Random Forest RMSE:", evaluate_model(rf_model, X_test, y_test))

        # XGBoost
        if xgb_installed:
            xgb_params = params['model'].get('xgboost', {})
            xgb_model = train_xgboost(X_train, y_train, **xgb_params)
            print("XGBoost RMSE:", evaluate_model(xgb_model, X_test, y_test))

    else:
        print("❌ Feature-engineered dataset not found at", data_path)
