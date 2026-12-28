# Batch scoring scripts also have init() and run(), but run() gets a LIST OF FILES
# (a "mini-batch") instead of one JSON request.
import os
import glob
import mlflow.sklearn
import pandas as pd


def init():
    global model
    model_dir = os.getenv("AZUREML_MODEL_DIR")                  # Same as online: where Azure put the model
    mlmodel = glob.glob(os.path.join(model_dir, "**", "MLmodel"), recursive=True)[0]
    model = mlflow.sklearn.load_model(os.path.dirname(mlmodel))


def run(mini_batch):
    # mini_batch = a list of file paths, e.g. ['.../part_1.csv', '.../part_2.csv']
    results = []
    for file_path in mini_batch:
        df = pd.read_csv(file_path)
        preds = model.predict(df)
        results.append(pd.DataFrame({
            "file": os.path.basename(file_path),                # Which file each prediction came from
            "row": range(len(df)),                              # Row number within that file
            "prediction": preds,
        }))
    # Return a table: Azure appends every mini-batch's rows into ONE output file
    return pd.concat(results)