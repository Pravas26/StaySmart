# tests/test_models.py

import pandas as pd
import numpy as np
from src import models

def test_split_data():
    df = pd.DataFrame({
        'feature1': [1,2,3,4],
        'price': [10,20,30,40]
    })
    X_train, X_test, y_train, y_test = models.split_data(df)
    assert len(X_train) + len(X_test) == 4

def test_linear_regression():
    X_train = pd.DataFrame({'f':[1,2,3]})
    y_train = pd.Series([2,4,6])
    model = models.train_linear_regression(X_train, y_train)
    preds = model.predict(pd.DataFrame({'f':[4]}))
    assert preds[0] > 7.5 and preds[0] < 8.5  # close to 8
