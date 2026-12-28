# Same as blue's script, except run() labels its answer so we can see
# which deployment handled each request during the traffic split.
import os
import glob
import json
import mlflow.sklearn
import pandas as pd


def init():
    global model
    model_dir = os.getenv("AZUREML_MODEL_DIR")
    mlmodel = glob.glob(os.path.join(model_dir, "**", "MLmodel"), recursive=True)[0]
    model = mlflow.sklearn.load_model(os.path.dirname(mlmodel))
    print("GREEN model loaded from", os.path.dirname(mlmodel))


def run(raw_data):
    payload = json.loads(raw_data)["input_data"]
    df = pd.DataFrame(payload["data"], columns=payload["columns"])
    preds = model.predict(df)
    # NEW: wrap the predictions with a label naming this deployment
    return {"deployment": "green", "predictions": preds.tolist()}