# ---- Imports -------------------------------------------------------------
import argparse
import os
import mlflow
import mlflow.sklearn                     # MLflow's scikit-learn tools (save/load models)
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score

# ---- Inputs and outputs, passed in by Azure as flags ----------------------
parser = argparse.ArgumentParser()
parser.add_argument("--train_data", type=str)                 # INPUT: folder holding train.csv (from prep)
parser.add_argument("--test_data", type=str)                  # INPUT: folder holding test.csv (from prep)
parser.add_argument("--alpha", type=float, default=0.1)       # INPUT: Ridge penalty (0.1 won your sweep)
parser.add_argument("--model_out", type=str)                  # OUTPUT: folder to save the model into
args = parser.parse_args()

# ---- Load the files the prep component wrote -------------------------------
train = pd.read_csv(os.path.join(args.train_data, "train.csv"))
test = pd.read_csv(os.path.join(args.test_data, "test.csv"))

X_train, y_train = train.drop(columns=["target"]), train["target"]
X_test, y_test = test.drop(columns=["target"]), test["target"]

# ---- Train, evaluate and log inside ONE MLflow run --------------------------
mlflow.autolog()
with mlflow.start_run():
    model = Ridge(alpha=args.alpha)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)
    mlflow.log_metric("test_rmse", rmse)
    mlflow.log_metric("test_r2", r2)
    print(f"alpha={args.alpha}  rmse={rmse:.2f}  r2={r2:.3f}")

# ---- Save the model in MLflow format to the output folder --------------------
# MLflow format = the model file + a description of how to load and run it.
# The pipeline passes this folder on; in Week 3 you'll register it as a model.
mlflow.sklearn.save_model(model, args.model_out)