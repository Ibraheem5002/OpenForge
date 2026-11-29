import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
X=np.arange(1,9).reshape(-1,1); y=np.array([5,9,15,23,35,49,65,85])
m=make_pipeline(PolynomialFeatures(degree=2),LinearRegression()); m.fit(X,y); p=m.predict(X)
plt.scatter(X,y); plt.plot(X,p); plt.title('Polynomial Regression'); plt.show()
