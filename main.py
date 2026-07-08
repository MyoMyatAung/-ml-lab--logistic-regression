import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

if __name__ == "__main__":
  df = pd.read_csv("data/ChurnData.csv")
  df = df[['tenure', 'age', 'address', 'ed', 'callcard', 'churn', 'wireless']]
  df['wireless'] = df['wireless'].astype('int')
  df['churn'] = df['churn'].astype('int')
  X = df[['tenure', 'age', 'address', 'ed', 'callcard', 'wireless']].to_numpy()
  y = df['churn'].to_numpy()
  X_norm = StandardScaler().fit(X).transform(X)
  X_train, X_test, y_train, y_test = train_test_split(X_norm, y, test_size=0.2, random_state=4)
  LR = LogisticRegression().fit(X_train, y_train)
  yhat = LR.predict(X_test)
  print("Y Hat",yhat[0:10])
  yhat_prob = LR.predict_proba(X_test)
  print("Y Hat Prob",yhat_prob[0:10])
  
  print("Log Loss: %.2f" % log_loss(y_test, yhat_prob))
  
  coefficients = pd.Series(LR.coef_[0], index=['tenure', 'age', 'address', 'ed', 'callcard', 'wireless'])
  coefficients.sort_values().plot(kind='barh')
  plt.title("Feature Coefficients in Logistic Regression Model")
  plt.xlabel("Coefficient Value")
  plt.show()