# Compares "production" data to the training data, one feature at a time,
# using the Kolmogorov-Smirnov (KS) test, one of the tests Azure ML uses for numeric drift.
# KS asks: "could these two sets of values come from the same distribution?"
import pandas as pd
from scipy.stats import ks_2samp

reference = pd.read_csv("lab08/train/diabetes_train.csv").drop(columns=["target"])  # What "normal" looks like
production = pd.read_csv("lab08/test/diabetes_test.csv").drop(columns=["target"])   # New incoming data

# Simulate a real-world change: this year's patients have higher BMI and s5 values
production["bmi"] = production["bmi"] + 0.03     # Shift BMI upward
production["s5"] = production["s5"] * 1.5        # Spread s5 wider

print(f"{'feature':<8} {'KS stat':>8} {'p-value':>9}  drift?")
for col in reference.columns:
    stat, p = ks_2samp(reference[col], production[col])   # stat: 0 = identical, 1 = totally different
    flag = "YES" if p < 0.05 else "no"                    # p < 0.05 -> unlikely to be the same distribution
    print(f"{col:<8} {stat:>8.3f} {p:>9.4f}  {flag}")