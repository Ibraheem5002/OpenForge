from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import numpy as np
y=[3,-.5,2,7]; p=[2.5,0,2,8]; mse=mean_squared_error(y,p)
print("MAE",mean_absolute_error(y,p)); print("MSE",mse); print("RMSE",np.sqrt(mse)); print("R2",r2_score(y,p))
