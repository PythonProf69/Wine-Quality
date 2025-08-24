import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

df=pd.read_csv('winequality-red.csv')
# print(df.head())
# print(df['quality'].value_counts())
# print(df.isnull().sum())
# print(df.shape)

#for data visualization and understanding correlation between different columns
# sns.countplot(x='quality',data=df)
# plt.show()
# plt=plt.figure(figsize=(5,5))
# sns.barplot(x='quality',y='volatile acidity',data=df)
# plt.show()
# correlation=df.corr()
# plt.figure(figsize=(10,10))
# sns.heatmap(correlation, cbar=True, square=True, fmt='.1f', annot=True, annot_kws={'size':8}, cmap='Blues')
# plt.show()

x=df.drop('quality',axis=1)
y=df['quality'].apply(lambda y_value:1 if y_value>=7 else 0)

x_train, x_test, y_train, y_test =train_test_split(x,y,test_size=.2, random_state=2)
model=RandomForestClassifier()
model.fit(x_train,y_train)
x_test_prediction=model.predict(x_test)
test_data_accuracy=accuracy_score(x_test_prediction, y_test)
print('Accuracy:',test_data_accuracy)
joblib.dump(model,'wine_quality_model.pkl')
