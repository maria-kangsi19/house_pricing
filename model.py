import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

train=pd.read_csv('train.csv')
test=pd.read_csv('test.csv')
y_test=pd.read_csv('sample_submission.csv')

print(train.head())
print(test.tail())
print(train.columns)
print(test.columns)
print(train.shape)
print(test.shape)
print(train.info())
print(test.info())

train=train[['GrLivArea','BedroomAbvGr','FullBath','SalePrice']]
test=test[['GrLivArea','BedroomAbvGr','FullBath']]

train.isnull().sum()
train.duplicated().sum()

train.drop_duplicates()

model=LinearRegression()
x_train=train.drop(columns=('SalePrice'))
y_train=train['SalePrice']
x_test=test

model.fit(x_train,y_train)
y_pred=model.predict(x_test)
y_test=y_test.drop(columns=('Id'))
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("mean asbsolute error:",mae)
print("mean squared error:",mse)
print("r2 score:",r2)

plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='red', linewidth=2)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.show()