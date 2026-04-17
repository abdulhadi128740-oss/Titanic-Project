import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


#________________________________________________________________________________________________________________________________________________________
#___________________________________________________________________________DAY 3 _______________________________________________________________________
#________________________________________________________________________________________________________________________________________________________

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print("--- First 5 Rows ---")
print(train.head())

print("\n--- Missing Values (Day 3 Analysis) ---")
print(train.isnull().sum())

df = train.copy()

df['Age'] = df['Age'].fillna(df['Age'].mean())

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

df = df.drop('Cabin', axis=1)

df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

print("\n--- Shape after cleaning ---")
print(df.shape)

print("\n--- Max Fare (Fixed typo) ---")
print(df['Fare'].max())

print("\n--- Survival by Gender ---")
print(df.groupby('Sex')['Survived'].mean())

print("\n--- Top 5 Youngest Passengers ---")
df_sorted = df.sort_values(by='Age', ascending=True)
print(df_sorted[['Name', 'Age']].head())



#________________________________________________________________________________________________________________________________________________________
#___________________________________________________________________________DAY 4 _______________________________________________________________________
#________________________________________________________________________________________________________________________________________________________

#Survival Rate
survival_rate = df['Survived'].value_counts(normalize=True) * 100
survival_rate.plot(kind='bar')
plt.title('Survival Rate')
plt.ylabel('Percentage')
print("\n--- Overall Survival Rate ---") 
plt.show()
print(survival_rate)

sns.barplot(x='Sex', y='Survived', data=df)
plt.title('Survival Rate by Gender')
plt.show()

sns.boxplot(x='Pclass', y='Fare', data=df)
plt.title('Fare Distribution by Passenger Class')
plt.show()

df['FamilySize']= df['SibSp'] + df['Parch'] + 1
sns.barplot(x='FamilySize', y='Survived', data=df)
plt.title('Survival Rate by Family Size')
plt.show()

sns.histplot(df['Age'], color='green', bins=30)
plt.title('Age Distribution')
plt.show()

sns.histplot(data=df, x='Age', hue='Survived', palette=['red', 'green'])
plt.title('Age Distribution by Survival')
plt.show()

survival=df['Survived'].value_counts()
plt.pie(survival, labels=['Survived', 'Not Survived'], autopct='%1.1f%%', colors=['red', 'green'])
plt.title('Survival percentage')
plt.show()

sns.scatterplot(x='Age', y='Fare', data=df)
plt.title('Age vs Fare')
plt.show()



#________________________________________________________________________________________________________________________________________________________
#___________________________________________________________________________DAY 5 _______________________________________________________________________
#________________________________________________________________________________________________________________________________________________________

df['Embarked'].fillna("S", inplace=True)

df = df.drop(['Name', 'Ticket', 'PassengerId'], axis=1)

df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

x = df.drop("Survived", axis=1)
y = df["Survived"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)
print("\n--- Accuracy Score ---", accuracy_score(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.show()