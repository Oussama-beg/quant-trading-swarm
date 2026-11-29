
import pandas as pd
import numpy as np
import matplotlib
import sklearn
import tensorflow as tf
import ta

print("===== MARKET ANALYSIS AGENT =====")

print("Pandas:", pd.__version__)
print("NumPy:", np.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Scikit-learn:", sklearn.__version__)
print("TensorFlow:", tf.__version__)

print("\nAll libraries imported successfully!")

# Test a simple calculation
prices = np.array([100, 102, 105, 103, 108])

print("\nStock prices:", prices)
print("Average price:", np.mean(prices))

print("\nEnvironment is ready!")