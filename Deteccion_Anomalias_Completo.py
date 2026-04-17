import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# =========================================================
# 1. FUNCIONES BÁSICAS
# =========================================================
def gaussian_1d(x, mu, sigma2):
    return (1 / np.sqrt(2 * np.pi * sigma2)) * np.exp(-((x - mu) ** 2) / (2 * sigma2))


def gaussian_independiente(x, mu, var):
    """
    Producto de gaussianas independientes por dimensión.
    """
    p = 1.0
    for i in range(len(x)):
        p *= gaussian_1d(x[i], mu[i], var[i])
    return p


def gaussian_multivariada(x, mu, Sigma, Sigma_inv, det_Sigma):
    n = len(mu)
    diff = x - mu
    coef = 1 / (((2 * np.pi) ** (n / 2)) * np.sqrt(det_Sigma))
    expo = -0.5 * diff.T @ Sigma_inv @ diff
    return coef * np.exp(expo)


def mahalanobis(x, mu, Sigma_inv):
    diff = x - mu
    return np.sqrt(diff.T @ Sigma_inv @ diff)


# =========================================================
# 2. EJEMPLO 1D
# =========================================================
def ejemplo_1d():
    print("\n" + "=" * 60)
    print("EJEMPLO 1D")
    print("=" * 60)

    np.random.seed(1)

    # Datos normales + unos outliers
    X_normal = np.random.normal(loc=50, scale=5, size=120)
    X_anom = np.array([20, 25, 80, 90])
    X_all = np.concatenate([X_normal, X_anom])

    mu = np.mean(X_normal)
    var = np.var(X_normal)
    sigma = np.sqrt(var)

    print(f"Media (1D) = {mu:.6f}")
    print(f"Varianza (1D) = {var:.6f}")
    print(f"Desviación estándar (1D) = {sigma:.6f}")

    probs = np.array([gaussian_1d(x, mu, var) for x in X_all])

    # epsilon: percentil pequeño de los datos normales
    eps = np.percentile([gaussian_1d(x, mu, var) for x in X_normal], 2)
    print(f"Epsilon (1D) = {eps:.10f}")

    is_anomaly = probs < eps
    detected = X_all[is_anomaly]

    print("\nValores detectados como anomalías (1D):")
    for x in detected:
        p = gaussian_1d(x, mu, var)
        print(f"x = {x:8.4f}   p(x) = {p:.10f}")

    # Figura
    x_grid = np.linspace(min(X_all) - 5, max(X_all) + 5, 500)
    y_grid = gaussian_1d(x_grid, mu, var)

    plt.figure(figsize=(9, 4))
    plt.plot(x_grid, y_grid, 'k-', linewidth=2, label='Densidad normal estimada')
    plt.scatter(X_normal, np.zeros_like(X_normal), alpha=0.6, label='Datos normales')
    plt.scatter(X_anom, np.zeros_like(X_anom), color='red', s=55, label='Anomalías simuladas')
    plt.axhline(eps, color='purple', linestyle='--', linewidth=1.5, label=r'$\varepsilon$ (referencia)')
    plt.xlabel("x")
    plt.ylabel("Densidad")
    plt.title("Detección de anomalías en una dimensión")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("anomalias_1d.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Figura guardada: anomalias_1d.png")


# =========================================================
# 3. EJEMPLO 3D: MODELO INDEPENDIENTE
# =========================================================
def ejemplo_3d_independiente():
    print("\n" + "=" * 60)
    print("EJEMPLO 3D - MODELO INDEPENDIENTE")
    print("=" * 60)

    np.random.seed(2)

    # Datos normales
    X_normal = np.column_stack([
        np.random.normal(170, 5, 180),   # altura
        np.random.normal(70, 8, 180),    # peso
        np.random.normal(44, 3, 180)     # espalda
    ])

    # Anomalías sintéticas
    X_anom = np.array([
        [145, 40, 30],
        [200, 110, 58],
        [150, 100, 34],
        [190, 50, 55],
        [160, 120, 60]
    ], dtype=float)

    X_all = np.vstack([X_normal, X_anom])

    mu = np.mean(X_normal, axis=0)
    var = np.var(X_normal, axis=0)
    sigma = np.sqrt(var)

    nombres = ["Altura", "Peso", "Espalda"]

    print("Media por dimensión:")
    for i, nombre in enumerate(nombres):
        print(f"  {nombre:10s}: {mu[i]:.6f}")

    print("\nVarianza por dimensión:")
    for i, nombre in enumerate(nombres):
        print(f"  {nombre:10s}: {var[i]:.6f}")

    print("\nDesviación estándar por dimensión:")
    for i, nombre in enumerate(nombres):
        print(f"  {nombre:10s}: {sigma[i]:.6f}")

    probs = np.array([gaussian_independiente(x, mu, var) for x in X_all])

    # epsilon usando normales
    probs_normales = np.array([gaussian_independiente(x, mu, var) for x in X_normal])
    eps = np.percentile(probs_normales, 2)

    print(f"\nEpsilon (modelo independiente) = {eps:.12f}")

    is_anomaly = probs < eps
    X_detected = X_all[is_anomaly]
    probs_detected = probs[is_anomaly]

    print("\nVectores detectados como anomalías (modelo independiente):")
    for x, p in zip(X_detected, probs_detected):
        print(f"x = {x}   p(x) = {p:.12f}")

    # Figura 3D
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    normales = X_all[~is_anomaly]
    ax.scatter(normales[:, 0], normales[:, 1], normales[:, 2], s=22, label='Normales')
    if len(X_detected) > 0:
        ax.scatter(X_detected[:, 0], X_detected[:, 1], X_detected[:, 2],
                   c='red', s=55, label='Anomalías')

    ax.set_xlabel("Altura")
    ax.set_ylabel("Peso")
    ax.set_zlabel("Espalda")
    ax.set_title("Detección de anomalías 3D (independencia)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("anomalias_3d_independiente.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Figura guardada: anomalias_3d_independiente.png")

    return X_normal, X_anom, X_all


# =========================================================
# 4. EJEMPLO 3D: GAUSSIANO MULTIVARIADO COMPLETO
# =========================================================
def ejemplo_3d_multivariado():
    print("\n" + "=" * 60)
    print("EJEMPLO 3D - GAUSSIANO MULTIVARIADO COMPLETO")
    print("=" * 60)

    np.random.seed(3)

    # Datos normales correlacionados
    mu_real = np.array([170, 70, 44], dtype=float)
    Sigma_real = np.array([
        [25, 18,  8],
        [18, 64, 12],
        [ 8, 12,  9]
    ], dtype=float)

    X_normal = np.random.multivariate_normal(mu_real, Sigma_real, size=180)

    # Anomalías sintéticas
    X_anom = np.array([
        [145, 40, 30],
        [200, 110, 58],
        [150, 100, 34],
        [190, 50, 55],
        [160, 120, 60]
    ], dtype=float)

    X_all = np.vstack([X_normal, X_anom])

    mu = np.mean(X_normal, axis=0)
    Sigma = np.cov(X_normal, rowvar=False)
    var = np.diag(Sigma)
    sigma = np.sqrt(var)

    Sigma_inv = np.linalg.inv(Sigma)
    det_Sigma = np.linalg.det(Sigma)

    nombres = ["Altura", "Peso", "Espalda"]

    print("Vector media:")
    for i, nombre in enumerate(nombres):
        print(f"  {nombre:10s}: {mu[i]:.6f}")

    print("\nVarianzas diagonales:")
    for i, nombre in enumerate(nombres):
        print(f"  {nombre:10s}: {var[i]:.6f}")

    print("\nDesviaciones estándar:")
    for i, nombre in enumerate(nombres):
        print(f"  {nombre:10s}: {sigma[i]:.6f}")

    print("\nMatriz de covarianza:")
    print(Sigma)

    probs = np.array([
        gaussian_multivariada(x, mu, Sigma, Sigma_inv, det_Sigma)
        for x in X_all
    ])

    dists = np.array([
        mahalanobis(x, mu, Sigma_inv)
        for x in X_all
    ])

    # epsilon usando normales
    probs_normales = np.array([
        gaussian_multivariada(x, mu, Sigma, Sigma_inv, det_Sigma)
        for x in X_normal
    ])
    eps = np.percentile(probs_normales, 2)

    print(f"\nEpsilon (multivariado) = {eps:.16f}")

    is_anomaly = probs < eps
    X_detected = X_all[is_anomaly]
    probs_detected = probs[is_anomaly]
    dists_detected = dists[is_anomaly]

    print("\nVectores detectados como anomalías (modelo multivariado):")
    for x, p, dm in zip(X_detected, probs_detected, dists_detected):
        print(f"x = {x}   p(x) = {p:.16f}   D_M(x) = {dm:.6f}")

    # Figura 3D
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    normales = X_all[~is_anomaly]
    ax.scatter(normales[:, 0], normales[:, 1], normales[:, 2], s=22, label='Normales')
    if len(X_detected) > 0:
        ax.scatter(X_detected[:, 0], X_detected[:, 1], X_detected[:, 2],
                   c='red', s=55, label='Anomalías')

    ax.set_xlabel("Altura")
    ax.set_ylabel("Peso")
    ax.set_zlabel("Espalda")
    ax.set_title("Detección de anomalías 3D (Gaussiano multivariado)")
    ax.legend()
    plt.tight_layout()
    plt.savefig("anomalias_3d_multivariado.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Figura guardada: anomalias_3d_multivariado.png")

    # Gráfica de distancias de Mahalanobis
    plt.figure(figsize=(8, 4))
    plt.plot(dists, marker='o', linestyle='None', alpha=0.8)
    umbral_dm = np.percentile(dists[:len(X_normal)], 98)
    plt.axhline(umbral_dm, color='red', linestyle='--', label='Percentil 98 de normales')
    plt.xlabel("Índice del dato")
    plt.ylabel("Distancia de Mahalanobis")
    plt.title("Distancias de Mahalanobis")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("mahalanobis.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Figura guardada: mahalanobis.png")


# =========================================================
# 5. COMPARACIÓN CON K-MEANS (IDEA ILUSTRATIVA)
# =========================================================
def comparacion_con_kmeans():
    print("\n" + "=" * 60)
    print("COMPARACIÓN CON K-MEANS")
    print("=" * 60)

    print("k-means:")
    print(" - Agrupa por proximidad a centroides.")
    print(" - Particiona el espacio.")
    print(" - No es, por sí mismo, un detector probabilístico de anomalías.")

    print("\nModelo gaussiano:")
    print(" - Estima densidad/probabilidad.")
    print(" - Identifica rareza mediante p(x) pequeña.")
    print(" - La distancia de Mahalanobis mide desviación respecto a la nube de datos.")


# =========================================================
# 6. EJECUCIÓN PRINCIPAL
# =========================================================
if __name__ == "__main__":
    print("\nINICIANDO DETECCIÓN DE ANOMALÍAS...\n")

    ejemplo_1d()
    ejemplo_3d_independiente()
    ejemplo_3d_multivariado()
    comparacion_con_kmeans()

    print("\n" + "=" * 60)
    print("ARCHIVOS GENERADOS")
    print("=" * 60)
    print(" - anomalias_1d.png")
    print(" - anomalias_3d_independiente.png")
    print(" - anomalias_3d_multivariado.png")
    print(" - mahalanobis.png")
    print("\nScript terminado correctamente.")
