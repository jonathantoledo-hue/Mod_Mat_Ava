import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.animation import FuncAnimation, PillowWriter

# =========================
# MATRIZ DE TRANSICIÓN
# =========================
P = np.array([
    [0.5, 0.3, 0.2],
    [0.2, 0.4, 0.4],
    [0.1, 0.1, 0.8]
])

states = ["Rainy", "Cloudy", "Sunny"]

# =========================
# SIMULACIÓN
# =========================
def simular_markov(P, estado_inicial, pasos):
    estado = estado_inicial
    trayectoria = [estado]

    for _ in range(pasos):
        estado = np.random.choice(range(len(P)), p=P[estado])
        trayectoria.append(estado)

    return trayectoria


# =========================
# TRAYECTORIA
# =========================
N = 50
trayectoria = simular_markov(P, 0, N)

print("\n=== TRAYECTORIA ===")
for i, s in enumerate(trayectoria):
    print(f"Paso {i:2d}: {states[s]}")

plt.figure(figsize=(10,4))
plt.plot(trayectoria, marker='o')
plt.yticks(range(len(states)), states)
plt.xlabel("Tiempo")
plt.ylabel("Estado")
plt.title("Cadena de Markov: clima con tres estados")
plt.grid(True)
plt.savefig("markov_trayectoria_3estados.png", dpi=300, bbox_inches="tight")
plt.close()

print("Figura guardada: markov_trayectoria_3estados.png")

# =========================
# DISTRIBUCIÓN ESTACIONARIA
# =========================
eigvals, eigvecs = np.linalg.eig(P.T)
pi = eigvecs[:, np.isclose(eigvals, 1)]
pi = pi[:, 0].real
pi = pi / np.sum(pi)

print("\n=== DISTRIBUCIÓN ESTACIONARIA ===")
for i, val in enumerate(pi):
    print(f"{states[i]}: {val:.6f}")

# =========================
# CONVERGENCIA
# =========================
pi0 = np.array([1.0, 0.0, 0.0])   # inicia en Rainy
pis = [pi0]

for _ in range(30):
    pi0 = pi0 @ P
    pis.append(pi0)

pis = np.array(pis)

plt.figure(figsize=(8,5))
for i in range(len(states)):
    plt.plot(pis[:, i], label=states[i])

plt.xlabel("Tiempo")
plt.ylabel("Probabilidad")
plt.title("Convergencia a distribución estacionaria")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("markov_convergencia_3estados.png", dpi=300, bbox_inches="tight")
plt.close()

print("Figura guardada: markov_convergencia_3estados.png")

# =========================
# GRAFO
# =========================
G = nx.DiGraph()

for i in range(len(states)):
    G.add_node(i, label=states[i])

for i in range(len(states)):
    for j in range(len(states)):
        if P[i, j] > 0:
            G.add_edge(i, j, weight=P[i, j])

pos = {
    0: (-1, 1),   # Rainy
    1: ( 1, 1),   # Cloudy
    2: ( 0,-1)    # Sunny
}

plt.figure(figsize=(7,6))
nx.draw(G, pos, with_labels=True, labels={i: states[i] for i in range(len(states))},
        node_size=2500, node_color="lightgreen", arrowsize=20)
labels = nx.get_edge_attributes(G, 'weight')
nx.draw_networkx_edge_labels(G, pos, edge_labels=labels)
plt.title("Cadena de Markov como grafo")
plt.savefig("markov_grafo_3estados.png", dpi=300, bbox_inches="tight")
plt.close()

print("Figura guardada: markov_grafo_3estados.png")

# =========================
# ANIMACIÓN
# =========================
fig, ax = plt.subplots(figsize=(7,4))
ax.set_xlim(0, N)
ax.set_ylim(-0.5, len(states)-0.5)
ax.set_yticks(range(len(states)))
ax.set_yticklabels(states)
ax.set_xlabel("Tiempo")
ax.set_ylabel("Estado")
ax.set_title("Animación de la cadena de Markov")

line, = ax.plot([], [], 'o-')

def init():
    line.set_data([], [])
    return (line,)

def update(frame):
    x = list(range(frame+1))
    y = trayectoria[:frame+1]
    line.set_data(x, y)
    return (line,)

anim = FuncAnimation(fig, update, frames=len(trayectoria),
                     init_func=init, interval=300, blit=True)

anim.save("markov_animado_3estados.gif", writer=PillowWriter(fps=5))
plt.close()

print("Animación guardada: markov_animado_3estados.gif")

print("\n=== ARCHIVOS GENERADOS ===")
print(" - markov_trayectoria_3estados.png")
print(" - markov_convergencia_3estados.png")
print(" - markov_grafo_3estados.png")
print(" - markov_animado_3estados.gif")
