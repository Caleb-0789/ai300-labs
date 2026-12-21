# ---- Imports -------------------------------------------------------------
import argparse   # Built-in Python library for reading command-line arguments
import mlflow     # Experiment tracking: records parameters, metrics and models
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ---- Read inputs from the command line ------------------------------------
# Lets you run the script like:
#   python train.py --data diabetes.csv --alpha 0.5
# instead of hard-coding the file path and alpha inside the code.
# This matters because the data path is different on your laptop and in Azure,
# and Azure passes the real cloud path in through --data.

parser = argparse.ArgumentParser()        # Create the "argument reader"

parser.add_argument("--data", type=str)   # Expect --data followed by a file path (text)
parser.add_argument("--alpha", type=float, default=1.0)
                                          # Expect --alpha followed by a number;
                                          # if it's not given, use 1.0

args = parser.parse_args()                # Read what was typed; results are stored as
                                          # args.data and args.alpha

# ---- Turn on MLflow tracking ----------------------------------------------
# From here on, MLflow automatically records the model's parameters (alpha),
# training metrics and the trained model file. In Azure, these show up in the
# job's Metrics and Outputs tabs.
mlflow.autolog()

# ---- Load data and split (familiar territory) ------------------------------
df = pd.read_csv(args.data)               # Load the CSV from whatever path was passed in
X = df.drop(columns=["target"])           # Features: every column except target
y = df["target"]                          # Label: disease progression score
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42  # 80/20 split; fixed seed so runs are repeatable
)

# ---- Train ---------------------------------------------------------------
model = Ridge(alpha=args.alpha)           # Ridge regression; alpha = regularization strength
model.fit(X_train, y_train)

# ---- Evaluate and log -----------------------------------------------------
preds = model.predict(X_test)
rmse = mean_squared_error(y_test, preds) ** 0.5   # Root mean squared error
r2 = r2_score(y_test, preds)                      # R-squared

mlflow.log_metric("test_rmse", rmse)      # Record our own metrics in MLflow
mlflow.log_metric("test_r2", r2)          # (autolog doesn't calculate test-set scores)

print(f"alpha={args.alpha}  rmse={rmse:.2f}  r2={r2:.3f}")   # Show results in the terminal/logs