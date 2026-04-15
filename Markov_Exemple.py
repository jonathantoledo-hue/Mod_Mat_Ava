import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.animation import FuncAnimation, PillowWriter

# =========================
# MATRIZ DE TRANSICIÓN
# =========================
P = np.array([
    [0.8, 0.2],
    [0.4, 0.6]
])
states = ["Soleado", "Lluvioso"]
#states = ["Soleado ☀️", "Lluvioso 🌧"]

# =========================
# SIMULACIÓN
# =========================
def simular_markov(P, estado_inicial, pasos):
    estado = estado_inicial
    trayectoria = [estado]

    for _ in range(pasos):
        estado = np.random.choice(len(P), p=P[estado])
        trayectoria.append(estado)

    return trayectoria


# =========================
# EJECUCIÓN
# =========================
N = 50
trayectoria = simular_markov(P, 0, N)

print("\n=== TRAYECTORIA ===")
for i, s in enumerate(trayectoria):
    print(f"Paso {i:3d}: {states[s]}")


# =========================
# GRÁFICA DE TRAYECTORIA
# =========================
plt.figure(figsize=(10,4))
plt.plot(trayectoria, marker='o')
plt.yticks(range(len(states)), states)
plt.xlabel("Tiempo")
plt.ylabel("Estado")
plt.title("Cadena de Markov (clima)")
plt.grid(True)
plt.savefig("markov_trayectoria.png", dpi=300)
plt.close()
#plt.rcParams['font.family'] = 'Noto Color Emoji'
print("Figura guardada: markov_trayectoria.png")


# =========================
# DISTRIBUCIÓN ESTACIONARIA
# =========================
eigvals, eigvecs = np.linalg.eig(P.T)
pi = eigvecs[:, np.isclose(eigvals, 1)]
pi = pi[:,0]
pi = pi / np.sum(pi)

print("\n=== DISTRIBUCIÓN ESTACIONARIA ===")
for i, val in enumerate(pi.real):
    print(f"{states[i]}: {val:.4f}")


# =========================
# CONVERGENCIA
# =========================
pi0 = np.array([1,0])
pis = [pi0]

for _ in range(30):
    pi0 = pi0 @ P
    pis.append(pi0)

pis = np.array(pis)

plt.figure()
for i in range(len(states)):
    plt.plot(pis[:,i], label=states[i])

plt.xlabel("Tiempo")
plt.ylabel("Probabilidad")
plt.title("Convergencia a distribución estacionaria")
plt.legend()
plt.grid(True)

plt.savefig("markov_convergencia.png", dpi=300)
plt.close()

print("Figura guardada: markov_convergencia.png")


# =========================
# GRAFO (NETWORKX)
# =========================
G = nx.DiGraph()

for i in range(len(states)):
    G.add_node(i, label=states[i])

for i in range(len(states)):
    for j in range(len(states)):
        if P[i,j] > 0:
            G.add_edge(i, j, weight=P[i,j])

pos = nx.spring_layout(G)

plt.figure()
nx.draw(G, pos, with_labels=True, node_size=2000, node_color="lightblue")
labels = nx.get_edge_attributes(G, 'weight')
nx.draw_networkx_edge_labels(G, pos, edge_labels=labels)

plt.title("Cadena de Markov como grafo")
plt.savefig("markov_grafo.png", dpi=300)
plt.close()

print("Figura guardada: markov_grafo.png")


# =========================
# ANIMACIÓN
# =========================
fig, ax = plt.subplots(figsize=(6,4))
ax.set_xlim(0, N)
ax.set_ylim(-0.5, len(states)-0.5)

line, = ax.plot([], [], 'o-')
ax.set_yticks(range(len(states)))
ax.set_yticklabels(states)
ax.set_xlabel("Tiempo")
ax.set_ylabel("Estado")
ax.set_title("Animación de la cadena de Markov")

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

anim.save("markov_animado.gif", writer=PillowWriter(fps=5))
plt.close()

print("Animación guardada: markov_animado.gif")


# =========================
# FINAL
# =========================
print("\n=== ARCHIVOS GENERADOS ===")
print(" - markov_trayectoria.png")
print(" - markov_convergencia.png")
print(" - markov_grafo.png")
print(" - markov_animado.gif")
