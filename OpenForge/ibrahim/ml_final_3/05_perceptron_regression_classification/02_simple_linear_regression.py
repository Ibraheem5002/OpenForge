import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
df=pd.DataFrame({'Hours':[1,2,3,4,5,6,7,8],'Marks':[35,42,50,55,63,70,76,85]}); X=df[['Hours']]; y=df.Marks
m=LinearRegression(); m.fit(X,y); p=m.predict(X)
print("Slope",m.coef_[0],"Intercept",m.intercept_); print("MAE",mean_absolute_error(y,p),"MSE",mean_squared_error(y,p),"R2",r2_score(y,p))
plt.scatter(X.Hours,y); plt.plot(X.Hours,p); plt.xlabel('Hours'); plt.ylabel('Marks'); plt.show()
