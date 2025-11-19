import sys
import numpy as np, pandas as pd, matplotlib, seaborn as sns, sklearn

print("Python version:", sys.version)
print("numpy:", np.__version__)
print("pandas:", pd.__version__)
print("matplotlib:", matplotlib.__version__)
print("seaborn:", sns.__version__)
print("scikit-learn:", sklearn.__version__)



#Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets

#Load the Dataset
iris = datasets.load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

#Data Inspection
print(df.head())
print(df.info())
print(df.describe())

#Histogram
plt.figure(figsize=(6,4))
plt.hist(df['petal length (cm)'], bins=20, color='skyblue', edgecolor='black')
plt.title("Histogram of Petal Length")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Frequency")
plt.show()

#Box Plot grouped by species
plt.figure(figsize=(6,4))
sns.boxplot(x='species', y='sepal width (cm)', data=df, palette='pastel')
plt.title("Sepal Width Distribution by Species")
plt.show()

#Scatter plot
plt.figure(figsize=(6,4))
sns.scatterplot(x='petal length (cm)', y='petal width (cm)', hue='species', data=df, palette='Set1')
plt.title("Petal Length vs. Petal Width by Species")
plt.show()

#Correlation matrix
plt.figure(figsize=(6,4))
sns.heatmap(df.iloc[:,:4].corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.show()
