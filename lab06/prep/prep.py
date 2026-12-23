# ---- Imports -------------------------------------------------------------
import argparse                  # Reads command-line flags
import os                        # Builds file paths (folder + file name)
import pandas as pd
from sklearn.model_selection import train_test_split

# ---- Inputs and outputs, passed in by Azure as flags ----------------------
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=str)                          # INPUT: path to the raw CSV
parser.add_argument("--test_size", type=float, default=0.2)      # INPUT: share of rows for testing
parser.add_argument("--train_out", type=str)                     # OUTPUT: folder to write train.csv into
parser.add_argument("--test_out", type=str)                      # OUTPUT: folder to write test.csv into
args = parser.parse_args()

# ---- Do the one job this component is responsible for: splitting ----------
df = pd.read_csv(args.data)
train, test = train_test_split(df, test_size=args.test_size, random_state=42)

# ---- Write results into the output folders Azure gave us -------------------
# Azure creates these folders and passes their paths in; we just save files there.
train.to_csv(os.path.join(args.train_out, "train.csv"), index=False)
test.to_csv(os.path.join(args.test_out, "test.csv"), index=False)

print(f"train rows: {len(train)}  test rows: {len(test)}")