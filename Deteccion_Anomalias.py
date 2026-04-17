import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

np.random.seed(0)

# Datos normales (cluster)
X = np.random.multivariate_normal(
    mean=[0,0,0],
    cov=np.eye(3),
    size=200
)

# Anomalías
anom = np.random.uniform(-6,6,(10,3))

# Media y varianza
mu = np.mean(X, axis=0)
var = np.var(X, axis=0)

def prob(x):
    p = 1
    for i in range(len(x)):
        p *= (1/np.sqrt(2*np.pi*var[i])) * np.exp(-(x[i]-mu[i])**2/(2*var[i]))
    return p

# detectar anomalías
eps = 1e-3
anomalies = []

for x in np.vstack([X, anom]):
    if prob(x) < eps:
        anomalies.append(x)

anomalies = np.array(anomalies)

# gráfica
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.scatter(X[:,0], X[:,1], X[:,2], label='Normal')
ax.scatter(anom[:,0], anom[:,1], anom[:,2], color='red', label='Anomalías')

ax.set_title("Detección de anomalías 3D")
ax.legend()

plt.savefig("anomalias_3d.png", dpi=300)
plt.show()
