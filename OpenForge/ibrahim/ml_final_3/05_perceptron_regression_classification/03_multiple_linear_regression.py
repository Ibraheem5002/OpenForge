import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
df=pd.DataFrame({'Hours':[2,3,4,5,6,7,8,9,10,11],'Attendance':[60,65,70,75,80,82,85,88,90,95],'PreviousMarks':[50,55,60,62,68,70,75,78,82,85],'Marks':[45,50,56,61,67,72,77,82,88,93]})
X=df[['Hours','Attendance','PreviousMarks']]; y=df.Marks; Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
m=LinearRegression(); m.fit(Xtr,ytr); p=m.predict(Xte)
print("Coefficients",m.coef_,"Intercept",m.intercept_); print("MAE",mean_absolute_error(yte,p),"MSE",mean_squared_error(yte,p),"R2",r2_score(yte,p))
