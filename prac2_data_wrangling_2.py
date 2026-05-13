import pandas as pd
import numpy as np

data = {
    'Name':       ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'],
    'Maths':      [85, 90, np.nan, 45, 78, 200, 88, 92],
    'Science':    [80, np.nan, 70, 50, 85, 95, 1000, 88],
    'English':    [75, 85, 65, np.nan, 70, 80, 90, 95],
    'Attendance': [90, 85, 88, 92, np.nan, 95, 98, 40]
}

df = pd.DataFrame(data)
print(df)
print(df.isnull().sum())

# fill missing with mean
df['Maths'].fillna(df['Maths'].mean(), inplace=True)
df['Science'].fillna(df['Science'].mean(), inplace=True)
df['English'].fillna(df['English'].mean(), inplace=True)
df['Attendance'].fillna(df['Attendance'].mean(), inplace=True)

# fix invalid values (marks > 100)
df['Maths'] = np.where(df['Maths'] > 100, 100, df['Maths'])
df['Science'] = np.where(df['Science'] > 100, 100, df['Science'])

# outlier detection using IQR
def detect_outliers(col):
    Q1 = col.quantile(0.25)
    Q3 = col.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    return lower, upper

lower, upper = detect_outliers(df['Maths'])

# cap outliers
df['Maths'] = np.where(df['Maths'] > upper, upper,
              np.where(df['Maths'] < lower, lower, df['Maths']))

# log transform
df['Science_log'] = np.log(df['Science'] + 1)
print(df[['Science', 'Science_log']])

# min-max normalization
df['Attendance_norm'] = (df['Attendance'] - df['Attendance'].min()) / \
                        (df['Attendance'].max() - df['Attendance'].min())

print(df)
print(df.describe())
