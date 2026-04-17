import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

# Datos normales (operación sana)
mu = np.array([70, 5, 60])  # temperatura, vibración, ruido
cov = np.array([
    [20, 5, 3],
    [5, 2, 1],
    [3, 1, 10]
])

normal = np.random.multivariate_normal(mu, cov, 200)

# Anomalías (fallas)
anom = np.random.multivariate_normal([90, 10, 80], np.eye(3)*5, 15)

# --- gráfica ---
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(normal[:,0], normal[:,1], normal[:,2], c='blue', label='Normal')
ax.scatter(anom[:,0], anom[:,1], anom[:,2], c='red', label='Anomalía')

# media
ax.scatter(mu[0], mu[1], mu[2], c='black', s=100, marker='X', label='Media')

ax.set_xlabel('Temperatura')
ax.set_ylabel('Vibración')
ax.set_zlabel('Ruido')

ax.set_title('Detección de fallas en motores')
ax.legend()

plt.savefig("motores_anomalias.png", dpi=300)
print("Figura guardada como motores_anomalias.png")

plt.show()
