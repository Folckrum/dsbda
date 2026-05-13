import pandas as pd

df = pd.read_csv("Iris.csv")
print(df.head())

grouped = df.groupby('Species')

print(grouped.mean(numeric_only=True))
print(grouped.median(numeric_only=True))
print(grouped.min(numeric_only=True))
print(grouped.max(numeric_only=True))
print(grouped.std(numeric_only=True))

setosa     = df[df['Species'] == 'Iris-setosa']['SepalLengthCm'].tolist()
versicolor = df[df['Species'] == 'Iris-versicolor']['SepalLengthCm'].tolist()
virginica  = df[df['Species'] == 'Iris-virginica']['SepalLengthCm'].tolist()

print(setosa)
print(versicolor)
print(virginica)

setosa_df     = df[df['Species'] == 'Iris-setosa']
versicolor_df = df[df['Species'] == 'Iris-versicolor']
virginica_df  = df[df['Species'] == 'Iris-virginica']

features = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']

def stats(data, name):
    print(name)
    print(data[features].mean())
    print(data[features].std())
    print(data[features].quantile([0.25, 0.5, 0.75]))

stats(setosa_df, "Iris-setosa")
stats(versicolor_df, "Iris-versicolor")
stats(virginica_df, "Iris-virginica")
