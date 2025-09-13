# tests/test_preprocessing.py
import numpy as np
import pandas as pd
from src import preprocessing as prep

def test_basic_cleaning():
    df = pd.DataFrame({
        'log_price': [2.0, 3.0],
        'bathrooms': ['1', '2'],
        'host_response_rate': ['50%', '100%']
    })
    df_clean = prep.basic_cleaning(df)
    
    # Price conversion
    assert round(df_clean['price'].iloc[0],2) == round(np.exp(2.0),2)
    # Numeric conversion
    assert df_clean['bathrooms'].dtype.kind in 'fi'
    # Response rate
    assert df_clean['host_response_rate'].iloc[0] == 0.5

def test_parse_amenities():
    df = pd.DataFrame({
        'amenities': ['{"Wifi","TV"}', '{"Kitchen","Wifi"}']
    })
    df_feat = prep.parse_amenities(df, top_k=2)
    assert 'amen_wifi' in df_feat.columns
    assert 'amen_tv' in df_feat.columns
