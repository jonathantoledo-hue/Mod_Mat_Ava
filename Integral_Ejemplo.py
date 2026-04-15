import numpy as np
import matplotlib.pyplot as plt


def f(x):
    return np.exp(-x**2)


def montecarlo_integral(N, a=0.0, b=1.0, seed=None):
    if seed is not None:
        np.random.seed(seed)

    u = np.random.uniform(a, b, N)
    valores = f(u)
    I_est = (b - a) * np.mean(valores)

    return I_est, u, valores


def guardar_figura_integral(N=500, a=0.0, b=1.0, seed=42, filename="integral_mc.png"):
    I_est, u, valores = montecarlo_integral(N=N, a=a, b=b, seed=seed)

    # valor "real" aproximado fino
    x_fino = np.linspace(a, b, 5000)
    I_real = np.trapz(f(x_fino), x_fino)
    error = abs(I_real - I_est)

    plt.figure(figsize=(8, 5))

    # curva
    x = np.linspace(a, b, 400)
    y = f(x)
    plt.plot(x, y, "k-", linewidth=2, label=r"$f(x)=e^{-x^2}$")

    # puntos muestreados sobre la curva
    plt.scatter(u, valores, s=18, alpha=0.7, label="Muestras aleatorias")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Monte Carlo para la integral: N={N}, I≈{I_est:.6f}")
    plt.suptitle(f"Error ≈ {error:.6f}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print("\n=== INTEGRAL POR MONTE CARLO ===")
    print(f"N = {N}")
    print(f"I ≈ {I_est:.6f}")
    print(f"Valor de referencia ≈ {I_real:.6f}")
    print(f"Error ≈ {error:.6f}")
    print(f"Figura guardada como {filename}")


def guardar_convergencia_integral(
    N_min=100, N_max=5000, paso=100, a=0.0, b=1.0, filename="convergencia_integral.png"
):
    Ns = list(range(N_min, N_max + 1, paso))
    Is = []

    x_fino = np.linspace(a, b, 5000)
    I_real = np.trapz(f(x_fino), x_fino)

    print("\n=== CONVERGENCIA DE LA INTEGRAL ===")
    print("    N        I_N            error")

    for N in Ns:
        I_est, _, _ = montecarlo_integral(N=N, a=a, b=b, seed=None)
        Is.append(I_est)
        error = abs(I_real - I_est)

        print(f"{N:5d}   {I_est:11.6f}   {error:11.6f}")

    plt.figure(figsize=(8, 5))
    plt.plot(Ns, Is, marker="o", markersize=3, linewidth=1.3, label="Monte Carlo")
    plt.axhline(I_real, linestyle="--", color="red", linewidth=1.2, label="Valor de referencia")
    plt.xlabel("N")
    plt.ylabel("Aproximación de la integral")
    plt.title(r"Convergencia de $\int_0^1 e^{-x^2}\,dx$ por Monte Carlo")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nFigura guardada como {filename}")


if __name__ == "__main__":
    guardar_figura_integral(
        N=500,
        a=0.0,
        b=1.0,
        seed=42,
        filename="integral_mc.png",
    )

    guardar_convergencia_integral(
        N_min=100,
        N_max=5000,
        paso=100,
        a=0.0,
        b=1.0,
        filename="convergencia_integral.png",
    )

    print("\nArchivos generados:")
    print(" - integral_mc.png")
    print(" - convergencia_integral.png")
