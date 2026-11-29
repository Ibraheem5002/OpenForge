from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
X,_=make_blobs(n_samples=250,centers=3,cluster_std=1.2,random_state=42)
m=KMeans(n_clusters=3,random_state=42,n_init=10); labels=m.fit_predict(X)
print("Centers:\n",m.cluster_centers_); print("Silhouette:",silhouette_score(X,labels))
plt.scatter(X[:,0],X[:,1],c=labels); plt.scatter(m.cluster_centers_[:,0],m.cluster_centers_[:,1],marker='X',s=200); plt.show()
