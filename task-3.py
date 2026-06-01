import pandas as pd

df = pd.read_csv("dataset.csv")

print("Shape of Dataset:", df.shape)
print("\nColumns:")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head())

print(df.isnull().sum())

num_cols = df.select_dtypes(include=['int64','float64']).columns

for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)

    cat_cols = df.select_dtypes(include=['object']).columns

for col in cat_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

    print("Duplicates:", df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("Duplicates after removal:", df.duplicated().sum())

num_cols = df.select_dtypes(include=['int64','float64']).columns

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    df = df[(df[col] >= lower) & (df[col] <= upper)]

    print(df.dtypes)

# Example conversion
df['Age'] = df['Age'].astype(int)

df['Date'] = pd.to_datetime(df['Date'])

nominal_cols = ['Gender', 'City']

df = pd.get_dummies(df,
                    columns=nominal_cols,
                    drop_first=True)

from sklearn.preprocessing import OrdinalEncoder

encoder = OrdinalEncoder(categories=[
    ['Low', 'Medium', 'High']
])

df['Priority'] = encoder.fit_transform(df[['Priority']])

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

df['Purchased'] = le.fit_transform(df['Purchased'])

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

num_cols = df.select_dtypes(include=['int64','float64']).columns

df[num_cols] = scaler.fit_transform(df[num_cols])

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

df[num_cols] = scaler.fit_transform(df[num_cols])

columns_to_drop = ['ID', 'Name']

df.drop(columns=columns_to_drop,
        inplace=True,
        errors='ignore')

print(df.skew(numeric_only=True))

import numpy as np

for col in num_cols:
    if abs(df[col].skew()) > 1:
        df[col] = np.log1p(df[col] - df[col].min() + 1)
        print("Final Shape:", df.shape)

df.to_csv("cleaned_dataset.csv", index=False)

print("Dataset preprocessing completed successfully.")