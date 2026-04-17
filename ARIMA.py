import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

T = 200
t = np.arange(T)

# Serie con tendencia + estacionalidad
y = 0.1*t + 5*np.sin(2*np.pi*t/12) + np.random.normal(0,1,T)

plt.figure(figsize=(10,5))
plt.plot(t, y)
plt.title("Serie temporal (tendencia + estacionalidad)")
plt.xlabel("Tiempo")
plt.ylabel("Valor")
plt.show()
