# A scoring script needs exactly two functions:
#   init() - runs ONCE when the container starts: load the model into memory
#   run()  - runs on EVERY request: turn the input into predictions
import os
import glob
import json
import mlflow.sklearn
import pandas as pd


def init():
    global model                                   # 'global' so run() can use it later
    # Azure copies the registered model into the folder named by AZUREML_MODEL_DIR.
    model_dir = os.getenv("AZUREML_MODEL_DIR")
    # Find the MLmodel file wherever it sits inside that folder
    mlmodel = glob.glob(os.path.join(model_dir, "**", "MLmodel"), recursive=True)[0]
    model = mlflow.sklearn.load_model(os.path.dirname(mlmodel))
    print("Model loaded from", os.path.dirname(mlmodel))


def run(raw_data):
    # raw_data is the request body as text, e.g. the contents of sample-request.json
    payload = json.loads(raw_data)["input_data"]
    df = pd.DataFrame(payload["data"], columns=payload["columns"])   # Rebuild the table
    preds = model.predict(df)                                        # One prediction per row
    return preds.tolist()                                            # Lists convert to JSON; arrays don't