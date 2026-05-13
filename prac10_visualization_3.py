import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("Iris.csv")
print(df.head())
print(df.dtypes)

df.hist(figsize=(10, 8))
plt.suptitle("Histograms of Iris Features")
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(data=df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']])
plt.title("Boxplot of Iris Features")
plt.show()
