import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
df=pd.read_csv("C:\\Users\\ELCOT\\Downloads\\house_price_dataset.csv")
x=df[['Area_sqft']]
y=df['House_Price']
model=LinearRegression()
model.fit(x,y)
sqft=float(input("Enter house area in square feet:"))
new_area=pd.DataFrame ({'Area_sqft':[sqft]})
predicted_price=model.predict(new_area)
print("predicted price for 1200sqft house:",round(predicted_price[0],2))
xline=pd.DataFrame({'Area_sqft':np.linspace(x.min().iloc[0],x.max().iloc[0],100)})
y_line=model.predict(xline)
plt.scatter(x['Area_sqft'],y,label="actual prices")
plt.plot(xline['Area_sqft'],y_line,label="regression line")
plt.scatter(1200,predicted_price,marker='x',s=100,label="prediction")
plt.xlabel("Area(sqft)")
plt.ylabel("House price")
plt.title("House price prediction")
plt.legend()
plt.show()
