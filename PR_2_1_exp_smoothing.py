# ПР-2.1. Експоненціальне згладжування часового ряду
# Виконав: Воронецький Данило, група ТЦР-42
import matplotlib.pyplot as plt
import numpy as np
from data_series import D

M = 5
N = len(D)
D = np.array(D, dtype=float)
alphas = [(j + 1) / M for j in range(M)]     # 0.2, 0.4, 0.6, 0.8, 1.0
Z = np.zeros((M, N))

# s_0 = d_0;  s_t = alpha*d_t + (1-alpha)*s_{t-1}
for j, alf in enumerate(alphas):
    Z[j][0] = D[0]
    for k in range(1, N):
        Z[j][k] = D[k] * alf + Z[j][k - 1] * (1 - alf)

fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(10, 8))
ax0.plot(D)
ax0.set_title('Вихідний часовий ряд (кількість публікацій)')
ax1.plot(D, color='lightgray', label='вихідний')
for j in [0, 2]:
    ax1.plot(Z[j], label='alpha = %.1f' % alphas[j])
ax1.set_title('Експоненціальне згладжування')
ax1.legend()
pc = ax2.pcolor(Z, cmap='plasma')
ax2.set_yticks(np.arange(M) + 0.5)
ax2.set_yticklabels(['%.1f' % a for a in alphas])
ax2.set_ylabel('alpha')
ax2.set_xlabel('Час, t')
ax2.set_title('Рівні експоненціального згладжування')
fig.colorbar(pc, ax=ax2)
fig.tight_layout()
plt.show()

for j, a in enumerate(alphas):
    print("alpha = %.1f: std = %6.2f, mean |s_t - d_t| = %5.2f"
          % (a, Z[j].std(), np.abs(Z[j] - D).mean()))
