# ПР-2.1. Вейвлет-скейлограма часового ряду + порівняння базових вейвлетів
# (завдання на самостійну роботу п.3)
# Виконав: Воронецький Данило, група ТЦР-42
import matplotlib.pyplot as plt
import numpy as np
import pywt
from data_series import D

x = np.array(D, dtype=float)
N = len(x)
t = np.arange(N)
scales = np.arange(1, 31)
# для вейвлет-аналізу віднімаємо середнє, щоб постійна складова не домінувала
xc = x - x.mean()

# 1) Скейлограма на базі вейвлету MexH (як у методичці)
cwtmatr, freqs = pywt.cwt(xc, scales, "mexh")
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(10, 8))
ax1.plot(t, x)
ax1.grid(True)
ax1.set_ylabel("Кількість публікацій")
ax1.set_title("Динаміка публікацій")
im = ax2.pcolormesh(t, scales, cwtmatr, cmap="inferno", shading='auto')
ax2.set_ylabel("Масштаб a")
ax2.set_xlabel("Час, t")
ax2.set_title("Скейлограма на базі вейвлету MexH")
fig.colorbar(im, ax=ax2)
plt.show()

# 2) Порівняння скейлограм для різних базових вейвлетів
wavelets = [("mexh", "Мексиканський капелюх (MexH)"),
            ("morl", "Морле (Morlet)"),
            ("gaus1", "Гауссова хвиля (WAVE, gaus1)"),
            ("cmor1.5-1.0", "Комплексний Морле (модуль)")]
fig, axes = plt.subplots(len(wavelets), 1, sharex=True, figsize=(10, 11))
for ax, (w, title) in zip(axes, wavelets):
    coef, _ = pywt.cwt(xc, scales, w)
    coef = np.abs(coef) if np.iscomplexobj(coef) else coef
    im = ax.pcolormesh(t, scales, coef, cmap="inferno", shading='auto')
    ax.set_ylabel("Масштаб a")
    ax.set_title("Скейлограма: " + title)
    fig.colorbar(im, ax=ax)
    imax = np.unravel_index(np.argmax(np.abs(coef)), coef.shape)
    print("%-12s max|W| = %8.1f at scale a = %2d, t = %3d"
          % (w, np.abs(coef).max(), scales[imax[0]], t[imax[1]]))
axes[-1].set_xlabel("Час, t")
fig.tight_layout()
plt.show()

# 3) Вигляд самих базових вейвлетів
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, w in zip(axes, ["gaus1", "mexh", "morl"]):
    psi, xs = pywt.ContinuousWavelet(w).wavefun(level=10)
    ax.plot(xs, np.real(psi))
    ax.set_title(w)
    ax.grid(True)
fig.tight_layout()
plt.show()
