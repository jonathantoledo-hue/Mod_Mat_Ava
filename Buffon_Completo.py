import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# =========================================================
# 1. Experimento de Buffon
# =========================================================
def experimento_buffon(N, L=0.8, d=1.0, xmax=5.0, ymax=5.0, seed=None):
    if seed is not None:
        np.random.seed(seed)

    x_center = np.random.uniform(0, xmax, N)
    y_center = np.random.uniform(0, ymax, N)
    theta = np.random.uniform(0, np.pi, N)

    x1 = x_center - (L / 2) * np.cos(theta)
    y1 = y_center - (L / 2) * np.sin(theta)
    x2 = x_center + (L / 2) * np.cos(theta)
    y2 = y_center + (L / 2) * np.sin(theta)

    cross = np.floor(y1 / d) != np.floor(y2 / d)
    Nc = np.sum(cross)

    if Nc == 0:
        pi_est = np.nan
    else:
        pi_est = (2 * L * N) / (d * Nc)

    return pi_est, Nc, cross, x1, y1, x2, y2


# =========================================================
# 2. Monte Carlo del círculo
# =========================================================
def experimento_circulo(N, seed=None):
    if seed is not None:
        np.random.seed(seed)

    x = np.random.uniform(-1, 1, N)
    y = np.random.uniform(-1, 1, N)

    inside = x**2 + y**2 <= 1
    Nin = np.sum(inside)
    pi_est = 4 * Nin / N

    return pi_est, inside, x, y


# =========================================================
# 3. Figura Buffon
# =========================================================
def guardar_figura_buffon(
    N=1000, L=0.8, d=1.0, xmax=5.0, ymax=5.0, seed=42, filename="buffon.png"
):
    pi_est, Nc, cross, x1, y1, x2, y2 = experimento_buffon(
        N=N, L=L, d=d, xmax=xmax, ymax=ymax, seed=seed
    )

    error = abs(np.pi - pi_est) if not np.isnan(pi_est) else np.nan

    plt.figure(figsize=(8, 6))

    for y in np.arange(0, ymax + d, d):
        plt.axhline(y, color="black", linewidth=2)

    for i in range(N):
        if cross[i]:
            plt.plot([x1[i], x2[i]], [y1[i], y2[i]], "r-", linewidth=1.2)
        else:
            plt.plot([x1[i], x2[i]], [y1[i], y2[i]], "b-", linewidth=0.9)

    plt.xlim(0, xmax)
    plt.ylim(0, ymax)
    plt.gca().set_aspect("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Buffon: N={N}, cruces={Nc}, π≈{pi_est:.5f}")
    plt.suptitle(f"Error ≈ {error:.5f}")
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print("\n=== EXPERIMENTO DE BUFFON ===")
    print(f"N = {N}")
    print(f"Cruces = {Nc}")
    print(f"π ≈ {pi_est:.6f}")
    print(f"Error ≈ {error:.6f}")
    print(f"Figura guardada como {filename}")


# =========================================================
# 4. Figura círculo Monte Carlo
# =========================================================
def guardar_figura_circulo(N=3000, seed=42, filename="circulo_montecarlo.png"):
    pi_est, inside, x, y = experimento_circulo(N=N, seed=seed)
    error = abs(np.pi - pi_est)

    plt.figure(figsize=(6, 6))
    plt.scatter(x[inside], y[inside], s=6, label="Dentro del círculo")
    plt.scatter(x[~inside], y[~inside], s=6, label="Fuera del círculo")

    theta = np.linspace(0, 2 * np.pi, 400)
    plt.plot(np.cos(theta), np.sin(theta), "k-", linewidth=2)

    plt.gca().set_aspect("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Monte Carlo del círculo: N={N}, π≈{pi_est:.5f}")
    plt.suptitle(f"Error ≈ {error:.5f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print("\n=== MÉTODO DEL CÍRCULO ===")
    print(f"N = {N}")
    print(f"π ≈ {pi_est:.6f}")
    print(f"Error ≈ {error:.6f}")
    print(f"Figura guardada como {filename}")


# =========================================================
# 5. Convergencia comparativa
# =========================================================
def guardar_convergencia_comparativa(
    N_min=100, N_max=5000, paso=100, L=0.8, d=1.0, xmax=5.0, ymax=5.0,
    filename="comparacion_convergencia.png"
):
    Ns = list(range(N_min, N_max + 1, paso))
    pis_buffon = []
    pis_circulo = []

    print("\n=== CONVERGENCIA COMPARATIVA ===")
    print("    N        Buffon         error_B      Círculo        error_C")

    for N in Ns:
        pi_b, _, _, _, _, _, _ = experimento_buffon(
            N=N, L=L, d=d, xmax=xmax, ymax=ymax, seed=None
        )
        pi_c, _, _, _ = experimento_circulo(N=N, seed=None)

        pis_buffon.append(pi_b)
        pis_circulo.append(pi_c)

        err_b = abs(np.pi - pi_b)
        err_c = abs(np.pi - pi_c)

        print(f"{N:5d}   {pi_b:11.6f}   {err_b:11.6f}   {pi_c:11.6f}   {err_c:11.6f}")

    plt.figure(figsize=(9, 5))
    plt.plot(Ns, pis_buffon, marker="o", markersize=3, linewidth=1.3, label="Buffon")
    plt.plot(Ns, pis_circulo, marker="s", markersize=3, linewidth=1.3, label="Círculo")
    plt.axhline(np.pi, linestyle="--", color="red", linewidth=1.2, label="π real")
    plt.xlabel("N")
    plt.ylabel("Estimación de π")
    plt.title("Comparación de convergencia: Buffon vs Monte Carlo del círculo")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nFigura guardada como {filename}")


# =========================================================
# 6. Animación Buffon
# =========================================================
def guardar_animacion_buffon(
    N=200, L=0.8, d=1.0, xmax=5.0, ymax=5.0, seed=42, filename="buffon_animado.gif"
):
    np.random.seed(seed)

    x_center = np.random.uniform(0, xmax, N)
    y_center = np.random.uniform(0, ymax, N)
    theta = np.random.uniform(0, np.pi, N)

    x1 = x_center - (L / 2) * np.cos(theta)
    y1 = y_center - (L / 2) * np.sin(theta)
    x2 = x_center + (L / 2) * np.cos(theta)
    y2 = y_center + (L / 2) * np.sin(theta)

    cross = np.floor(y1 / d) != np.floor(y2 / d)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    for y in np.arange(0, ymax + d, d):
        ax.axhline(y, color="black", linewidth=2)

    title = ax.set_title("Experimento de Buffon animado")
    text_info = ax.text(
        0.02, 0.98, "", transform=ax.transAxes,
        va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85)
    )

    def init():
        text_info.set_text("Agujas: 0\nCruces: 0\nπ ≈ --")
        return [text_info]

    def update(frame):
        i = frame
        color = "red" if cross[i] else "blue"
        ax.plot([x1[i], x2[i]], [y1[i], y2[i]], color=color, linewidth=1.3)

        n_actual = i + 1
        cruces_actuales = np.sum(cross[:n_actual])

        if cruces_actuales > 0:
            pi_est = (2 * L * n_actual) / (d * cruces_actuales)
            text_info.set_text(
                f"Agujas: {n_actual}\n"
                f"Cruces: {cruces_actuales}\n"
                f"π ≈ {pi_est:.6f}"
            )
        else:
            text_info.set_text(
                f"Agujas: {n_actual}\n"
                f"Cruces: {cruces_actuales}\n"
                f"π ≈ --"
            )

        return [text_info, title]

    anim = FuncAnimation(
        fig, update, frames=N, init_func=init,
        interval=80, blit=False, repeat=False
    )

    anim.save(filename, writer=PillowWriter(fps=12))
    plt.close()

    print(f"\nAnimación guardada como {filename}")


# =========================================================
# 7. Ejecución principal
# =========================================================
if __name__ == "__main__":
    guardar_figura_buffon(
        N=1000,
        L=0.8,
        d=1.0,
        xmax=5.0,
        ymax=5.0,
        seed=42,
        filename="buffon.png",
    )

    guardar_figura_circulo(
        N=3000,
        seed=42,
        filename="circulo_montecarlo.png",
    )

    guardar_convergencia_comparativa(
        N_min=100,
        N_max=5000,
        paso=100,
        L=0.8,
        d=1.0,
        xmax=5.0,
        ymax=5.0,
        filename="comparacion_convergencia.png",
    )

    guardar_animacion_buffon(
        N=200,
        L=0.8,
        d=1.0,
        xmax=5.0,
        ymax=5.0,
        seed=42,
        filename="buffon_animado.gif",
    )

    print("\nArchivos generados:")
    print(" - buffon.png")
    print(" - circulo_montecarlo.png")
    print(" - comparacion_convergencia.png")
    print(" - buffon_animado.gif")
