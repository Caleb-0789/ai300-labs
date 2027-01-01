# ---- Imports -------------------------------------------------------------
import argparse   # Reads command-line arguments (--data, --alpha)
import mlflow     # Experiment tracking
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ---- Read inputs from the command line ------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=str)                  # Path to the CSV
parser.add_argument("--alpha", type=float, default=1.0)  # Ridge penalty strength
args = parser.parse_args()

# ---- Turn on MLflow autologging -------------------------------------------
mlflow.autolog()

# ---- Load data and split --------------------------------------------------
df = pd.read_csv(args.data)
X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---- NEW: open ONE MLflow run and keep it open for everything below ---------
# In an Azure ML job, start_run() attaches to the job's own run, so autolog's
# training metrics AND our test metrics all land in the same place.
with mlflow.start_run():

    # Train (autolog records alpha + training metrics here)
    model = Ridge(alpha=args.alpha)
    model.fit(X_train, y_train)

    # Evaluate on the held-out test set
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    r2 = r2_score(y_test, preds)

    # Log our own test metrics into the SAME run
    mlflow.log_metric("test_rmse", rmse)
    mlflow.log_metric("test_r2", r2)

    print(f"alpha={args.alpha}  rmse={rmse:.2f}  r2={r2:.3f}")
# The run closes automatically when this indented block ends.
print("Trained automatically by GitHub Actions")