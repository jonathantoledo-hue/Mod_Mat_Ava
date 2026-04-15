import numpy as np
import matplotlib.pyplot as plt


def f(x):
    return np.exp(-x**2)


def promedio_acumulado_integral(N=200, a=0.0, b=1.0, seed=42):
    np.random.seed(seed)

    u = np.random.uniform(a, b, N)
    valores = f(u)

    suma_acum = np.cumsum(valores)
    promedios = (b - a) * suma_acum / np.arange(1, N + 1)

    # valor de referencia fino
    x_fino = np.linspace(a, b, 5000)
    I_real = np.trapz(f(x_fino), x_fino)

    print("\n=== PROMEDIO ACUMULADO DE LA INTEGRAL ===")
    print("   n        U_n          f(U_n)         I_n")
    for n in range(N):
        print(f"{n+1:4d}   {u[n]:10.6f}   {valores[n]:10.6f}   {promedios[n]:10.6f}")

    # Figura doble
    fig, axs = plt.subplots(2, 1, figsize=(8, 8))

    # Arriba: curva y puntos
    x = np.linspace(a, b, 400)
    axs[0].plot(x, f(x), 'k-', linewidth=2, label=r'$f(x)=e^{-x^2}$')
    axs[0].scatter(u, valores, s=25, alpha=0.75, color='blue', label='Muestras')
    axs[0].set_title("Muestras aleatorias bajo la curva")
    axs[0].set_xlabel("x")
    axs[0].set_ylabel("f(x)")
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    # Abajo: promedio acumulado
    axs[1].plot(range(1, N + 1), promedios, 'b-', linewidth=1.5, label='Promedio acumulado')
    axs[1].axhline(I_real, color='red', linestyle='--', linewidth=1.5, label='Valor de referencia')
    axs[1].set_title(r'Convergencia de $I_n=\frac{1}{n}\sum_{i=1}^n f(U_i)$')
    axs[1].set_xlabel("n")
    axs[1].set_ylabel("Aproximación de la integral")
    axs[1].legend()
    axs[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("promedio_acumulado_integral.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nValor de referencia ≈ {I_real:.6f}")
    print(f"Valor final Monte Carlo ≈ {promedios[-1]:.6f}")
    print("Figura guardada como promedio_acumulado_integral.png")


if __name__ == "__main__":
    promedio_acumulado_integral(N=200, a=0.0, b=1.0, seed=42)
