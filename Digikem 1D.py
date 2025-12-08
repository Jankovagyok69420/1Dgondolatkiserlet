# Dobozba zárt elektron 1D-ben, potenciális E=Gauss gát
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# Fizikai konstansok (SI)
hvonas = 1.05457181e-34  # Js (redukált Planck)
m_e = 9.1093837015e-31   # kg (elektron tömeg)
eV = 1.602176634e-19     # J

# Paraméterek
L = 1.0e-10        # doboz hossza (m)
N = 200            # belső pontok száma (diszkr. pontok)
num_states = 10    # mennyi alacsonyabb állapotot jelenítünk meg

# Diskretizációs rács (N belső pont + 2 határpont)
x = np.linspace(0, L, N + 2)
x_int = x[1:-1]            # interior pontok
dx = x_int[1] - x_int[0]

# Potenciál paraméterek (kezdőérték)
V0 = 10000 * eV    # J (pl. 10000 eV = 10 keV; állítsd át, ha akarsz)
x0 = L / 2         # gát közepe
sigma = 0.1 * L    # gát szélessége

# Gauss potenciál csak interior pontokon
def make_potential(V0_val, sigma_val):
    V_int = V0_val * np.exp(- (x_int - x0)**2 / (2 * sigma_val**2))
    return np.diag(V_int)

V = make_potential(V0, sigma)

# Második derivált (centrális differencia) mátrix D2 (N x N)
diag = np.full(N, -2.0)
off = np.full(N - 1, 1.0)
D2 = (np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)) / dx**2

# Kinetikus operátor
T = - (hvonas**2) / (2.0 * m_e) * D2

# Hamilton
H = T + V

# Sajátértékek és -vektorok
eigvals, eigvecs = la.eigh(H)

# Kiválasztjuk az első num_states-et
E_numerical_J = eigvals[:num_states]          # Joule-ban
E_numerical_eV = E_numerical_J / eV

# Az eigenvektorok (la.eigh) normáltak: sum(v_i^2) = 1 (Euclidean)
# Ahhoz, hogy a diszkrét közelítésnél a folyamatos hullámfüggvényre
# ∫|ψ|^2 dx ≈ sum |ψ_i|^2 dx = 1 teljesüljön:
# psi_i_cont = v_i / sqrt(dx)
# általános megoldás: norm = sqrt(sum(v^2) * dx); psi = v / norm

psi_int = eigvecs[:, :num_states].copy()
psi = np.zeros((N + 2, num_states))  # teljes rács (határok zérók)
for i in range(num_states):
    norm = np.sqrt(np.sum(np.abs(psi_int[:, i])**2) * dx)
    psi_int[:, i] /= norm
    psi[1:-1, i] = psi_int[:, i]   # határértékek 0

# Analitikus energiaszintek dobozban
n_vals = np.arange(1, num_states + 1)
E_analytic_J = (n_vals**2 * np.pi**2 * hvonas**2) / (2.0 * m_e * L**2)
E_analytic_eV = E_analytic_J / eV

# Kiírás: numerikus vs analitikus
print(f"Doboz hossza L={L:.3e} m, belső pontok N={N}, dx={dx:.3e} m\n")
print("n  E_numeric (eV)   E_analytic (eV)")
for i in range(num_states):
    print(f"{i+1:2d} {E_numerical_eV[i]:12.6f} {E_analytic_eV[i]:15.6f}")

# Plottolás: hullámfüggvények (függőlegesen eltolva energiák szerint)
fig, ax = plt.subplots(figsize=(6, 10))
plt.subplots_adjust(bottom=0.22)

lines = []
for i in range(num_states):
    line, = ax.plot(x, psi[:, i] + 1.0 * i, label=f"n={i+1}, E={E_numerical_eV[i]:.3f} eV")
    lines.append(line)

ax.set_xlabel("x (m)")
ax.set_ylabel("ψ + offset")
ax.grid(True)
ax.legend(loc='upper right', fontsize='small')

# Csúszkák tengelyei
ax_V0 = plt.axes([0.15, 0.12, 0.7, 0.03])
ax_sigma = plt.axes([0.15, 0.07, 0.7, 0.03])

slider_V0 = Slider(ax_V0, "V0 (eV)", 0.0, 2000.0, valinit=V0 / eV)  # eV-ben
slider_sigma = Slider(ax_sigma, "sigma (L)", 0.01, 0.3, valinit=sigma / L)

# Update függvény a csúszkákhoz
def update(val):
    global V0, sigma, H, eigvals, eigvecs, psi_int, psi
    V0 = slider_V0.val * eV
    sigma = slider_sigma.val * L

    V_new = make_potential(V0, sigma)
    H_new = T + V_new

    eigvals_new, eigvecs_new = la.eigh(H_new)
    E_new_eV = eigvals_new[:num_states] / eV
    psi_int_new = eigvecs_new[:, :num_states].copy()

    psi_new = np.zeros((N + 2, num_states))
    # normalizálás dx-szel és plot frissítés
    for i in range(num_states):
        norm = np.sqrt(np.sum(np.abs(psi_int_new[:, i])**2) * dx)
        psi_int_new[:, i] /= norm
        psi_new[1:-1, i] = psi_int_new[:, i]

        # frissítés a ploton (elöl-háttér: egész x rács)
        lines[i].set_ydata(psi_new[:, i] + 1.0 * i)
        lines[i].set_label(f"n={i+1}, E={E_new_eV[i]:.3f} eV")

        # Várhatóérték ellenőrzés (diszkrét integrál): <ψ|H|ψ> * dx
        E_expect_J = psi_int_new[:, i].conj() @ (H_new @ psi_int_new[:, i])
        E_expect_J *= dx
        E_expect_eV = E_expect_J / eV
        E_eig_eV = eigvals_new[i] / eV
        # debug ellenőrzés - ha eltérés nagy, írjuk ki
        if abs(E_expect_eV - E_eig_eV) > 1e-6:
            print(f"DEBUG: n={i+1}, eig={E_eig_eV:.6f} eV, expect={E_expect_eV:.6f} eV")

    ax.legend(loc='upper right', fontsize='small')
    fig.canvas.draw_idle()

slider_V0.on_changed(update)
slider_sigma.on_changed(update)

# Konvergencia-vizsgálat: E(N) függ az N diszkretizációtól
def energy_vs_N(N_list, V0_val=V0, sigma_val=sigma):
    E_levels = [[] for _ in range(num_states)]
    for N_test in N_list:
        x_test = np.linspace(0, L, N_test + 2)
        x_int_test = x_test[1:-1]
        dx_test = x_int_test[1] - x_int_test[0]

        # potenciál a teszt-rácsra
        V_int_test = V0_val * np.exp(- (x_int_test - x0)**2 / (2 * sigma_val**2))
        V_test = np.diag(V_int_test)

        # D2 mátrix és T
        diag_t = np.full(N_test, -2.0)
        off_t = np.full(N_test - 1, 1.0)
        D2_test = (np.diag(diag_t) + np.diag(off_t, 1) + np.diag(off_t, -1)) / dx_test**2
        T_test = - (hvonas**2) / (2.0 * m_e) * D2_test

        H_test = T_test + V_test
        eigvals_t, eigvecs_t = la.eigh(H_test)
        for n in range(num_states):
            E_levels[n].append(eigvals_t[n] / eV)
    return np.array(E_levels)

# Kis N-értékek vizsgálata (konvergencia ábra)
N_values = np.arange(20, 400, 20)
E_levels = energy_vs_N(N_values)

fig2, ax2 = plt.subplots(figsize=(7, 4.5))
for n in range(num_states):
    ax2.plot(N_values, E_levels[n], '-', label=f"n={n+1}")
ax2.set_xlabel("Kvadratúra pontok száma N")
ax2.set_ylabel("Energia (eV)")
ax2.set_title("Konvergencia: E(N) → pontos energia")
ax2.grid(True)
ax2.legend(fontsize='small')
plt.tight_layout()

plt.show()
