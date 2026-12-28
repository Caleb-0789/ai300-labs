# Splits the 89-row test set into 4 CSV files in lab11/batch-input/,
# like four separate data drops waiting to be scored.
import os
import numpy as np
import pandas as pd

test = pd.read_csv("lab08/test/diabetes_test.csv")
os.makedirs("lab11/batch-input", exist_ok=True)                 # Create the folder if needed

for i, part in enumerate(np.array_split(test, 4), start=1):     # 4 roughly equal chunks
    path = f"lab11/batch-input/part_{i}.csv"
    part.drop(columns=["target"]).to_csv(path, index=False)     # Remove the answers: we're predicting them
    print(f"{path}: {len(part)} rows")