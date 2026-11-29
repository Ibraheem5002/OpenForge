from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
X,_=make_blobs(n_samples=250,centers=3,random_state=42); m=KMeans(n_clusters=3,random_state=42,n_init=10); labels=m.fit_predict(X)
print('Centers',m.cluster_centers_); print('Inertia',m.inertia_); print('Silhouette',silhouette_score(X,labels))
plt.scatter(X[:,0],X[:,1],c=labels); plt.show()
