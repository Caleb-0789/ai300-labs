# Builds a JSON request file with 3 patients from the test set, in the format
# Azure ML expects for MLflow models: {"input_data": {"columns", "index", "data"}}
import json
import pandas as pd

test = pd.read_csv("lab08/test/diabetes_test.csv")   # The 89-row test set from Lab 8
sample = test.head(3)                                  # First 3 patients

X = sample.drop(columns=["target"])                    # Features only; the model predicts target
request = {
    "input_data": {
        "columns": list(X.columns),                    # Feature names, in order
        "index": list(range(len(X))),                  # Row numbers 0, 1, 2
        "data": X.values.tolist(),                     # The feature values, one list per patient
    }
}

with open("lab09/sample-request.json", "w") as f:
    json.dump(request, f, indent=2)                    # Save it for the invoke command

print("Saved lab09/sample-request.json")
print("True targets for comparison:", sample["target"].tolist())