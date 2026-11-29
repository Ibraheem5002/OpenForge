from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,Lasso,ElasticNet
from sklearn.metrics import mean_squared_error
X,y=make_regression(n_samples=250,n_features=10,noise=20,random_state=42); Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
for n,e in [('Ridge L2',Ridge()),('Lasso L1',Lasso(max_iter=10000)),('ElasticNet',ElasticNet(max_iter=10000))]:
 m=make_pipeline(StandardScaler(),e); m.fit(Xtr,ytr); print(n,'MSE',mean_squared_error(yte,m.predict(Xte)))
