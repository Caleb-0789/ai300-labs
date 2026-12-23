# Builds two folders (train/ and test/), each holding a CSV plus its MLTable file.
# The script writes the MLTable files itself, so there's nothing to type by hand.
import os
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("lab01/data/diabetes.csv")
# Same split as your pipeline (random_state=42) so results line up
train, test = train_test_split(df, test_size=0.2, random_state=42)

MLTABLE = """$schema: https://azuremlschemas.azureedge.net/latest/MLTable.schema.json
type: mltable
paths:
  - file: ./{name}
transformations:
  - read_delimited:
      delimiter: ','
      encoding: 'utf8'
      header: all_files_same_headers
"""

for split_name, frame in [("train", train), ("test", test)]:
    folder = os.path.join("lab08", split_name)                 # lab08/train or lab08/test
    os.makedirs(folder, exist_ok=True)                         # Create the folder if needed
    csv_name = f"diabetes_{split_name}.csv"
    frame.to_csv(os.path.join(folder, csv_name), index=False)  # Write the data
    with open(os.path.join(folder, "MLTable"), "w") as f:      # Write the reading instructions
        f.write(MLTABLE.format(name=csv_name))
    print(f"{split_name}: {len(frame)} rows -> {folder}")