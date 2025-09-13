# main.py

import os
import logging
import yaml
import pandas as pd
import numpy as np

import src.preprocessing as pp
import src.models as md

# --- Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Load params ---
params_path = "config/params.yaml"
with open(params_path) as f:
    params = yaml.safe_load(f)

# --- Paths ---
raw_path = "data/raw/Airbnb_Data.csv"
processed_path = "data/processed/airbnb_processed.csv"

logging.info("Pipeline started")

# --- Load raw data ---
df = pp.load_raw(raw_path)
logging.info("Raw data loaded")
logging.info(df.head())

# --- Preprocess data ---
def preprocess_data_pipeline(df, params):
    df = pp.basic_cleaning(df)
    df = pp.parse_amenities(df, top_k=params['preprocessing'].get('top_amenities', 10))
    df = pp.process_host_dates(df)
    df, encoders = pp.encode_categoricals(df, params['preprocessing'].get('categorical_cols', []))
    df, scalers = pp.scale_numerics(df, params['preprocessing'].get('numeric_cols', []))
    return df

df = preprocess_data_pipeline(df, params)
pp.save_processed(df, processed_path)
logging.info(f"Feature-engineered data saved to {processed_path}")

# --- Prepare numeric data for modeling ---
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if 'price' not in numeric_cols:
    raise ValueError("Target column 'price' is missing after preprocessing.")

# Drop rows with missing values in numeric columns
df_model = df[numeric_cols].dropna()

X = df_model.drop('price', axis=1)
y = df_model['price']

# --- Split data ---
X_train, X_test, y_train, y_test = md.split_data(
    df_model, target_col='price',
    test_size=params['model'].get('test_size', 0.2),
    random_state=params['model'].get('random_state', 42)
)

# --- Train models ---
# Linear Regression
lr_model = md.train_linear_regression(X_train, y_train)
rmse_lr = md.evaluate_model(lr_model, X_test, y_test)
logging.info(f"Linear Regression RMSE: {rmse_lr:.2f}")

# Random Forest
rf_params = params['model'].get('random_forest', {})
rf_model = md.train_random_forest(
    X_train, y_train,
    n_estimators=rf_params.get('n_estimators', 100),
    max_depth=rf_params.get('max_depth', 10)
)
rmse_rf = md.evaluate_model(rf_model, X_test, y_test)
logging.info(f"Random Forest RMSE: {rmse_rf:.2f}")

# XGBoost (optional)
if md.xgb_installed:
    xgb_model = md.train_xgboost(X_train, y_train)
    rmse_xgb = md.evaluate_model(xgb_model, X_test, y_test)
    logging.info(f"XGBoost RMSE: {rmse_xgb:.2f}")
else:
    logging.warning("XGBoost not installed, skipping XGBoost training.")
