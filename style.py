
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from warnings import filterwarnings

from sklearn.model_selection import train_test_split

filterwarnings('ignore')
df=pd.read_csv(r"C:\Users\acer\Downloads\insurance_data.csv")
print(df)
x=df[["age"]]
y=df["bought_insurance"]
(X_train,X_test,y_train,y_test)=train_test_split(x,y,test_size=0.2,random_state=30)
print(X_train)
print(X_test)
print(y_train)
print(y_test)
model=LogisticRegression()
model.fit(X_train,y_train)

print(model.coef_)
print(model.intercept_)
# print(c)
print(model.score(X_test,y_test))
res=model.predict([[50]])
print(res)