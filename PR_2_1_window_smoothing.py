# ПР-2.1. Віконне згладжування часового ряду
# Виконав: Воронецький Данило, група ТЦР-42
import matplotlib.pyplot as plt
import numpy as np
from data_series import D

M = 8                     # кількість рівнів згладжування (півширина вікна j = 0..M-1)
N = len(D)
D = np.array(D, dtype=float)
Z = np.zeros((M, N))

# Рівень j: ковзне середнє з вікном ширини w = 2j+1, центрованим у точці k
# s_k = 1/(2j+1) * sum_{l=-j..j} d_{k+l}; на краях ряду залишаємо вихідні значення
for j in range(M):
    Z[j] = D
    for k in range(j, N - j):
        Z[j][k] = D[k - j:k + j + 1].sum() / (2 * j + 1)

fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(10, 8))
ax0.plot(D)
ax0.set_title('Вихідний часовий ряд (кількість публікацій)')
ax1.plot(D, color='lightgray', label='вихідний')
ax1.plot(Z[M - 1], color='C1', label='w = %d' % (2 * (M - 1) + 1))
ax1.set_title('Згладжений ряд, вікно w = %d' % (2 * (M - 1) + 1))
ax1.legend()
pc = ax2.pcolor(Z, cmap='plasma')
ax2.set_title('Рівні віконного згладжування (вісь ординат — j, w = 2j+1)')
ax2.set_xlabel('Час, t')
fig.colorbar(pc, ax=ax2)
fig.tight_layout()
plt.show()

for j in [0, 3, 7]:
    print("j = %d (w = %2d): std = %6.2f" % (j, 2 * j + 1, Z[j][j:N - j].std()))
