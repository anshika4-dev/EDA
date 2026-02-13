# STEP 0: Importing required libraries for EDA

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

import warnings
warnings.filterwarnings("ignore")

# STEP 1: Loading the Titanic dataset (sample dataset for EDA)

df = sns.load_dataset("titanic")

# Previewing the dataset
df.head()

# STEP 2: Defining questions before analysis...!
# 1. What factors influence survival?
# 2. Does gender affect survival rate?
# 3. Does passenger class matter?
# 4. Does age play a role?
# 5. Are there missing or problematic values?

# STEP 3.1: Checking dataset shape
df.shape

# STEP 3.2: Inspecting column names, data types, and null values
df.info()

# STEP 3.3: Statistical summary of numerical columns
df.describe()

# STEP 4.1: Counting missing values per column
df.isnull().sum()

# STEP 4.2: Percentage of missing values
(df.isnull().sum() / len(df)) * 100

# STEP 5.1: Survival distribution
sns.countplot(x="survived", data=df)
plt.title("Survival Count")
plt.show()

# STEP 5.2: Gender distribution
sns.countplot(x="sex", data=df)
plt.title("Gender Distribution")
plt.show()

# STEP 6.1: Survival vs Gender
sns.countplot(x="survived", hue="sex", data=df)
plt.title("Survival by Gender")
plt.show()

# STEP 6.2: Survival vs Passenger Class
sns.countplot(x="pclass", hue="survived", data=df)
plt.title("Survival by Passenger Class")
plt.show()

# STEP 7.1: Age distribution
plt.figure(figsize=(8,5))
sns.histplot(df["age"], bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

# STEP 7.2: Age vs Survival
plt.figure(figsize=(8,5))
sns.boxplot(x="survived", y="age", data=df)
plt.title("Age vs Survival")
plt.show()

# STEP 8: Survival by Passenger Class and Gender
sns.catplot(
    x="pclass",
    hue="sex",
    col="survived",
    data=df,
    kind="count",
    height=4
)
plt.show()

# STEP 9.1: Selecting numerical columns
num_df = df.select_dtypes(include=["int64", "float64"])

# STEP 9.2: Computing correlation matrix
corr = num_df.corr()

# STEP 9.3: Plot correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# STEP 10.1: Checking for duplicate rows
df.duplicated().sum()

# STEP 10.2: Checking unique values in categorical columns
for col in df.select_dtypes(include="object"):
    print(col, ":", df[col].nunique())

# STEP 11: Key EDA conclusions
# - Gender and passenger class strongly affect survival
# - Age has moderate influence
# - Missing values exist and need treatment
# - Some features may require removal or encoding


