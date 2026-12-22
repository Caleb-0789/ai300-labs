# ---- Imports -------------------------------------------------------------
import mlflow                                   # MLflow's search API
from azure.ai.ml import MLClient                # Azure ML Python SDK: talks to your workspace
from azure.identity import DefaultAzureCredential   # Signs in using your existing 'az login'

# ---- Connect to your workspace ---------------------------------------------
# MLClient = a Python "remote control" for your workspace (the SDK version of 'az ml ...')
ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id="17368251-79c9-405c-8dba-f457f48366e9",
    resource_group_name="rg-ai300-wus3",
    workspace_name="ai300-lab",
)

# Every workspace has its own MLflow tracking server. Point MLflow at it,
# so searches read your cloud runs instead of the local mlruns folder.
tracking_uri = ml_client.workspaces.get("ai300-lab").mlflow_tracking_uri
mlflow.set_tracking_uri(tracking_uri)

# ---- Search the sweep's runs -----------------------------------------------
# No order_by here: Azure ML's MLflow server can return 0 rows when ordering
# by a metric, so we fetch all runs and sort them with pandas instead.
runs = mlflow.search_runs(
    experiment_names=["diabetes-ridge-sweep"],
)

# ---- Clean up and sort -------------------------------------------------------
runs = runs.dropna(subset=["metrics.test_rmse"])                      # Remove the parent run (no test metrics)
runs = runs.sort_values("metrics.test_rmse").reset_index(drop=True)   # Best (lowest RMSE) first

# ---- Add a train-vs-test gap column to check for overfitting ---------------
# gap = test error minus training error. Big positive gap = overfitting.
runs["gap"] = runs["metrics.test_rmse"] - runs["metrics.training_root_mean_squared_error"]

# ---- Show the comparison table ---------------------------------------------
cols = [
    "params.alpha",                               # The hyperparameter each trial used
    "metrics.training_root_mean_squared_error",   # Error on data the model trained on
    "metrics.test_rmse",                          # Error on held-out data
    "gap",                                        # test minus training
    "metrics.test_r2",                            # R-squared on held-out data
]
print(runs[cols].round(2).to_string(index=False))

# ---- Pick the winner programmatically --------------------------------------
best = runs.iloc[0]                             # First row = lowest test_rmse
print(f"\nBest alpha: {best['params.alpha']}  test_rmse: {best['metrics.test_rmse']:.2f}")
print(f"Best run ID: {best['run_id']}")