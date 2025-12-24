import pandas as pd

df = pd.read_csv("data/heart.csv")  # update path if needed
print(df.shape)
print(df.head())
print(df.info())
print(df.isnull().sum())
