import pandas as pd

dataset = pd.read_csv("raw/gestures.csv")

session_distribution = (
    dataset.groupby(["session_id", "gesture"])
    .size()
    .unstack(fill_value=0)
)

print(session_distribution)