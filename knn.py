import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
df=pd.read_csv('C:\\Users\\ELCOT\\Downloads\\weather (1).csv')
df.columns=df.columns.str.strip()
x=df[['Temperature','Humidity']].values
le=LabelEncoder()
y=le.fit_transform(df["Weather Condition"])
knn=KNeighborsClassifier(n_neighbors=5)
knn.fit(x,y)
temp=int(input("Enter Temperature:"))
hum=int(input("Enter Humidity:"))
pred=knn.predict([[temp,hum]])
pred_Weather=le.inverse_transform(pred)[0]
print("Predicted Weather:",pred_Weather)
plt.figure(figsize=(8,6))
colors=['grey','blue','orange']
for i,label in enumerate(le.classes_):
   plt.scatter(x[y==i,0],x[y==i,1],c=colors[i],label=label,s=100)
plt.scatter(temp,hum,c='red',marker='*',s=250,label='predicted')
plt.xlabel("Temperature")
plt.ylabel("Humidity")
plt.title("Weather Prediction using KNN")
plt.legend()
plt.show()
