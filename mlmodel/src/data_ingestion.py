import numpy as np
import pandas as pd

def load_data():
    df = pd.read_csv(r'/Users/kuldeepgaud/LoanPrediction_ml_model/mlmodel/data/raw/loan_data.csv')
    return df