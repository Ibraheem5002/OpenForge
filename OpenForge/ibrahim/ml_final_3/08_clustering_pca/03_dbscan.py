from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
X,_=make_moons(n_samples=250,noise=.08,random_state=42); Xs=StandardScaler().fit_transform(X); labels=DBSCAN(eps=.3,min_samples=5).fit_predict(Xs)
print('Cluster labels (-1 means noise):',set(labels)); plt.scatter(X[:,0],X[:,1],c=labels); plt.show()
