import pandas as pd
import numpy as np

df = pd.read_csv("Titanic-Dataset.csv")
print(df.head())
print(df.shape)

# missing values
print(df.isnull().sum())
print(df.describe())
print(df.info())
print(df.columns)
print(df.dtypes)

df['Age'] = df['Age'].astype(float)
df['Survived'] = df['Survived'].astype(int)

# fill missing
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# min-max normalization
df['Age_norm'] = (df['Age'] - df['Age'].min()) / (df['Age'].max() - df['Age'].min())
print(df[['Age', 'Age_norm']].head())

# encoding
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'])

print(df.head())
print(df.info())
