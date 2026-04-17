import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter


# =========================================================
# 1. REGLAS DEL ALGORITMO
# =========================================================
def asignar_clusters(X, centroides):
    """
    Asigna cada punto al centro más cercano.
    Regla de empate: si hay empate, se toma el ÚLTIMO índice mínimo.
    """
    clusters = []
    for x in X:
        dists = np.linalg.norm(x - centroides, axis=1)
        min_dist = np.min(dists)
        indices_min = np.where(np.isclose(dists, min_dist))[0]
        clusters.append(indices_min[-1])   # último índice en caso de empate
    return np.array(clusters)


def actualizar_centroides(X, clusters, k_actual):
    """
    Recalcula centroides.
    Si alguna clase queda vacía, se elimina.
    Devuelve:
      - nuevos_centroides
      - mapa_indices: qué clusters sobrevivieron
    """
    nuevos = []
    mapa_indices = []

    for i in range(k_actual):
        puntos = X[clusters == i]
        if len(puntos) == 0:
            continue  # eliminar cluster vacío
        nuevos.append(np.mean(puntos, axis=0))
        mapa_indices.append(i)

    return np.array(nuevos), mapa_indices


def reindexar_clusters(clusters, mapa_indices):
    """
    Si se eliminaron clusters vacíos, reindexa los labels.
    Ejemplo:
      mapa_indices = [0,2,3]
      entonces 0->0, 2->1, 3->2
    """
    nuevo_clusters = clusters.copy()
    for nuevo_idx, viejo_idx in enumerate(mapa_indices):
        nuevo_clusters[clusters == viejo_idx] = nuevo_idx
    return nuevo_clusters


def inercia(X, clusters, centroides):
    """
    Calcula la suma de cuadrados intra-cluster.
    """
    J = 0.0
    for i in range(len(centroides)):
        puntos = X[clusters == i]
        if len(puntos) > 0:
            J += np.sum((puntos - centroides[i])**2)
    return J


# =========================================================
# 2. ALGORITMO K-MEDIAS
# =========================================================
def kmeans(X, k, max_iter=100):
    """
    Ejecuta k-means:
      - centroides iniciales tomados de la muestra
      - criterio de paro: las clases no cambian
      - elimina clases vacías
    Guarda historia para animación.
    """
    # centroides iniciales desde la muestra
    idx_init = np.random.choice(len(X), k, replace=False)
    centroides = X[idx_init].copy()

    historia = []
    inercias = []

    prev_clusters = None

    print("\n=== INICIO K-MEDIAS ===")
    print(f"k inicial = {k}")
    print("Centroides iniciales:")
    print(centroides)

    for iteration in range(max_iter):
        clusters = asignar_clusters(X, centroides)

        # guardar estado antes de actualizar
        J = inercia(X, clusters, centroides)
        historia.append((centroides.copy(), clusters.copy(), J))
        inercias.append(J)

        print(f"\nIteración {iteration}")
        print(f"Número de centroides actuales: {len(centroides)}")
        print("Centroides:")
        print(centroides)
        print(f"Inercia = {J:.6f}")

        # criterio de paro: clases fijas
        if prev_clusters is not None:
            if len(prev_clusters) == len(clusters) and np.all(clusters == prev_clusters):
                print(f"\nConvergencia en iteración {iteration}")
                return centroides, clusters, historia, inercias

        # actualización
        nuevos_centroides, mapa_indices = actualizar_centroides(X, clusters, len(centroides))

        # si hubo eliminación de vacíos, reindexar clases
        clusters = reindexar_clusters(clusters, mapa_indices)

        centroides = nuevos_centroides
        prev_clusters = clusters.copy()

    print("\nSe alcanzó el número máximo de iteraciones.")
    return centroides, clusters, historia, inercias


# =========================================================
# 3. DATASET SINTÉTICO 2D
# =========================================================
def dataset_sintetico(seed=0):
    np.random.seed(seed)

    X1 = np.random.normal([2, 2], 0.45, (50, 2))
    X2 = np.random.normal([7, 7], 0.55, (50, 2))
    X3 = np.random.normal([2, 7], 0.50, (50, 2))

    X = np.vstack([X1, X2, X3])
    return X
def dataset_playeras_3d(seed=1):
    """
    Dataset sintético de tallas basado en:
    altura, peso, ancho de espalda.
    Se generan tres grupos aproximados:
    S, M, L.
    """
    np.random.seed(seed)

    # Grupo S
    S = np.column_stack([
        np.random.normal(158, 4, 25),   # altura
        np.random.normal(55, 4, 25),    # peso
        np.random.normal(38, 2, 25)     # espalda
    ])

    # Grupo M
    M = np.column_stack([
        np.random.normal(168, 4, 25),
        np.random.normal(68, 5, 25),
        np.random.normal(43, 2, 25)
    ])

    # Grupo L
    L = np.column_stack([
        np.random.normal(178, 4, 25),
        np.random.normal(82, 6, 25),
        np.random.normal(48, 2, 25)
    ])

    X = np.vstack([S, M, L])
    return X

# =========================================================
# 4. EJEMPLO TALLAS DE PLAYERA (1D)
# =========================================================
def ejemplo_playeras():
    alturas = np.array([150, 152, 155, 158, 160, 162, 165, 168, 170, 172, 175, 178, 180], dtype=float)
    X = alturas.reshape(-1, 1)

    centroides, clusters, historia, inercias = kmeans(X, k=3, max_iter=50)

    print("\n=== EJEMPLO PLAYERAS ===")
    for i in range(len(centroides)):
        grupo = X[clusters == i].flatten()
        print(f"Clase {i+1}: {grupo}")
        print(f"Representante = {centroides[i,0]:.2f}")

    plt.figure(figsize=(8, 2.5))
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

    for i in range(len(centroides)):
        pts = X[clusters == i].flatten()
        plt.scatter(pts, np.zeros_like(pts) + i, color=colors[i % len(colors)], s=60, label=f"Clase {i+1}")

    plt.scatter(centroides.flatten(), np.arange(len(centroides)), c='black', marker='x', s=180, linewidths=3, label='Centroides')
    plt.yticks(range(len(centroides)), [f"Clase {i+1}" for i in range(len(centroides))])
    plt.xlabel("Altura (cm)")
    plt.title("Ejemplo de tallas de playera con k-medias")
    plt.legend()
    plt.tight_layout()
    plt.savefig("kmeans_playeras.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Figura guardada: kmeans_playeras.png")


# =========================================================
# 5. FIGURA FINAL 2D
# =========================================================
def guardar_figura_final(X, centroides, clusters, filename="kmeans_final.png"):
    plt.figure(figsize=(6, 6))
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

    for i in range(len(centroides)):
        pts = X[clusters == i]
        plt.scatter(pts[:, 0], pts[:, 1], s=25, color=colors[i % len(colors)], label=f"Clase {i+1}")

    plt.scatter(centroides[:, 0], centroides[:, 1], c='black', marker='x', s=220, linewidths=3, label='Centroides')
    plt.title("k-medias: partición final")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada: {filename}")


# =========================================================
# 6. GRÁFICA DE INERCIA
# =========================================================
def guardar_inercia(inercias, filename="kmeans_inercia.png"):
    plt.figure(figsize=(7, 4))
    plt.plot(range(len(inercias)), inercias, marker='o')
    plt.xlabel("Iteración")
    plt.ylabel("Inercia")
    plt.title("Disminución de la inercia en k-medias")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada: {filename}")


# =========================================================
# 7. ANIMACIÓN
# =========================================================
def guardar_animacion(X, historia, filename="kmeans_animado.gif"):
    fig, ax = plt.subplots(figsize=(6, 6))
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

    xmin, ymin = np.min(X, axis=0) - 1
    xmax, ymax = np.max(X, axis=0) + 1

    def update(frame):
        ax.clear()
        centroides, clusters, J = historia[frame]

        for i in range(len(centroides)):
            pts = X[clusters == i]
            ax.scatter(pts[:, 0], pts[:, 1], s=25, color=colors[i % len(colors)], label=f"Clase {i+1}")

        ax.scatter(centroides[:, 0], centroides[:, 1], c='black', marker='x', s=220, linewidths=3, label='Centroides')

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"k-medias: iteración {frame}, inercia={J:.3f}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    anim = FuncAnimation(fig, update, frames=len(historia), interval=900, repeat=False)
    anim.save(filename, writer=PillowWriter(fps=1))
    plt.close()

    print(f"Animación guardada: {filename}")


# =========================================================
# 8. MÉTRICAS EXTRA (opcional simple)
# =========================================================
def silhouette_aproximado(X, clusters, centroides):
    """
    Aproximación simple del silhouette promedio.
    No optimizada, pero suficiente para clase.
    """
    n = len(X)
    valores = []

    for i in range(n):
        xi = X[i]
        ci = clusters[i]

        # a(i): distancia promedio dentro de su cluster
        mismo = X[clusters == ci]
        if len(mismo) > 1:
            a = np.mean([np.linalg.norm(xi - xj) for xj in mismo if not np.allclose(xi, xj)])
        else:
            a = 0

        # b(i): mínimo promedio a otro cluster
        b_vals = []
        for c in np.unique(clusters):
            if c == ci:
                continue
            otro = X[clusters == c]
            if len(otro) > 0:
                b_vals.append(np.mean([np.linalg.norm(xi - xj) for xj in otro]))

        b = min(b_vals) if len(b_vals) > 0 else 0

        if max(a, b) == 0:
            s = 0
        else:
            s = (b - a) / max(a, b)

        valores.append(s)

    return np.mean(valores)

def guardar_playeras_3d(X, centroides, clusters, filename="kmeans_playeras_3d.png"):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

    for i in range(len(centroides)):
        pts = X[clusters == i]
        ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            s=35, color=colors[i % len(colors)], label=f"Clase {i+1}"
        )

    ax.scatter(
        centroides[:, 0], centroides[:, 1], centroides[:, 2],
        c='black', marker='x', s=220, linewidths=3, label='Centroides'
    )

    ax.set_xlabel("Altura (cm)")
    ax.set_ylabel("Peso (kg)")
    ax.set_zlabel("Espalda (cm)")
    ax.set_title("k-medias para tallas de playera en 3D")
    ax.legend()

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada: {filename}")
def ejemplo_playeras_3d():
    X = dataset_playeras_3d(seed=1)

    centroides, clusters, historia, inercias = kmeans(X, k=3, max_iter=50)

    print("\n=== EJEMPLO PLAYERAS 3D ===")
    nombres = ["Altura", "Peso", "Espalda"]

    for i in range(len(centroides)):
        pts = X[clusters == i]
        print(f"\nClase {i+1}: {len(pts)} estudiantes")
        print("Centro:")
        for j, nombre in enumerate(nombres):
            print(f"  {nombre}: {centroides[i,j]:.2f}")

    guardar_playeras_3d(X, centroides, clusters, filename="kmeans_playeras_3d.png")
def guardar_codo(X, k_max=8, max_iter=100, filename="kmeans_codo.png"):
    inercias_k = []
    ks = range(1, k_max + 1)

    print("\n=== MÉTODO DEL CODO ===")
    print("  k      Inercia final")

    for k in ks:
        centroides, clusters, historia, inercias = kmeans(X, k=k, max_iter=max_iter)
        J_final = inercias[-1]
        inercias_k.append(J_final)
        print(f"{k:3d}   {J_final:12.6f}")

    plt.figure(figsize=(7, 4))
    plt.plot(list(ks), inercias_k, marker='o', linewidth=1.8)
    plt.xlabel("Número de clusters k")
    plt.ylabel("Inercia final")
    plt.title("Método del codo")
    plt.grid(True, alpha=0.3)
    plt.xticks(list(ks))
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Figura guardada: {filename}")
# =========================================================
# 9. EJECUCIÓN PRINCIPAL
# =========================================================
if __name__ == "__main__":
    np.random.seed(0)

    # -------- dataset sintético --------
    X = dataset_sintetico(seed=0)

    centroides, clusters, historia, inercias = kmeans(X, k=3, max_iter=50)

    print("\n=== RESULTADO FINAL ===")
    for i in range(len(centroides)):
        print(f"Clase {i+1}: {np.sum(clusters == i)} puntos")
        print(f"Centro = {centroides[i]}")

    sil = silhouette_aproximado(X, clusters, centroides)
    print(f"\nSilhouette promedio aproximado = {sil:.4f}")

    guardar_figura_final(X, centroides, clusters, filename="kmeans_final.png")
    guardar_inercia(inercias, filename="kmeans_inercia.png")
    guardar_animacion(X, historia, filename="kmeans_animado.gif")
    guardar_codo(X, k_max=8, max_iter=50, filename="kmeans_codo.png")
    # -------- ejemplo playeras --------
    ejemplo_playeras()
    # -------- ejemplo playeras en 3D --------
    ejemplo_playeras_3d()

    print("\n=== ARCHIVOS GENERADOS ===")
    print(" - kmeans_final.png")
    print(" - kmeans_inercia.png")
    print(" - kmeans_animado.gif")
    print(" - kmeans_playeras.png")
    print(" - kmeans_playeras_3d.png")
    print(" - kmeans_codo.png")
