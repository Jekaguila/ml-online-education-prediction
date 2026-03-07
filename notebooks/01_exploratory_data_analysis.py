# Exploratory Data Analysis
# Machine Learning for Online Education

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("../data/raw/student_data.csv")

print(data.head())

print(data.info())

print(data.describe())

# Distribution of dropout
sns.countplot(data=data, x="dropout")
plt.title("Dropout Distribution")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10,6))
sns.heatmap(data.corr(), cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()
