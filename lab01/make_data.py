from sklearn.datasets import load_diabetes

df = load_diabetes(as_frame=True).frame
df.to_csv("lab01/data/diabetes.csv", index=False)
print(df.shape)