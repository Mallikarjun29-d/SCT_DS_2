import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = pd.read_csv("train.csv")

print(data.head())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Fill missing Age values
data['Age'].fillna(data['Age'].mean(), inplace=True)

# Drop Cabin column (many missing values)
data.drop(columns=['Cabin'], inplace=True)

# Survival count plot
sns.countplot(x='Survived', data=data)
plt.title("Survival Count")
plt.show()

# Gender vs Survival
sns.countplot(x='Sex', hue='Survived', data=data)
plt.title("Survival by Gender")
plt.show()

# Age distribution
plt.hist(data['Age'], bins=30)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()