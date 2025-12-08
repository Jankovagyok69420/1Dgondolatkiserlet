# Dobozba zárt elektron 1D ben
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import matplotlib
matplotlib.use('TkAgg')
from numpy import ndarray, dtype, float64

#Fizikai konstansok (SI)
hvonas=1.05457181e-34 #Js
m_e=9.1093837015e-31 #Kg
#m_e=1.0
eV=1.602176634e-19  #J
#eV=1.0

#Paraméterrek
L=1.0e-10 #doboz hossza (m)
N=200 #ábrázolt pontok szama
num_states=3 #állapotok száma (n*pi)fázisú hullámfüggvény ahol n egész szám és őt adjuk meg

#derivalas
x=np.linspace(0,L,N+2)
x_int=x[1:-1]
dx=x_int[1]-x_int[0]

# Potenciális paraméterek
V0 = 10000*eV           # például 2 eV magas gát
x0 = L/2            # gát közepe
sigma = 0.1*L       # gát szélessége

# Gauss-potenciál csak az interior pontokon
V_int = V0 * np.exp( - (x_int - x0)**2 / (2 * sigma**2) )

#diagonális potenciálmátrix
V = np.diag(V_int)

#matrix
diag=np.full(N,-2.0)
off=np.full(N-1,1.0)
D2=(np.diag(diag)+np.diag(off,1)+np.diag(off,-1)) /dx**2

#Kinetikus energia operátora
T=-(hvonas**2) / (2*m_e) *D2

#hamilton operátora
H=T+V

#sajátértékek
eigvals, eigvecs=la.eigh(H)

#kiválasztjuk az első numstates
E_numerical_J=eigvals[:num_states]
E_numerical_eV=E_numerical_J /eV
psi_int=eigvecs[:,:num_states]

#normalizálás
psi=np.zeros((N+2, num_states))
for i in range(num_states):
    norm=np.sqrt(np.sum(psi_int[:,i]**2))
    psi_int[:,i]/=norm
    psi[1:-1,i]=psi_int[:,i]

#Analitikus megoldásból
n_vals=np.arange(1,num_states+1)
E_analitic_J=(n_vals**2*np.pi**2*hvonas**2)/(2.0*m_e*L**2)
E_analitic_eV=E_analitic_J/eV

#kiírás: numerikus vs analitikus
print(f"Doboz hossza L={L:.3e} m, pontok száma M={N}, dx={dx:.3e} m")
print("\nn E_numeric (eV) E_analytic (eV)")
for i in range(num_states):
    print(f"{i+1:2d} {E_numerical_eV[i]:12.6f} {E_numerical_eV[i]:12.6f}")

#ábra: első néhány hullámfüggvény(függőlegesen eltolva az energiákal)
plt.figure(figsize=(6,9))
for i in range(num_states):
    plt.plot(x,
             psi[:,i]+1.0*i,
             label=f"n={i+1}, E={E_numerical_eV[i]:4f}eV")
from matplotlib.widgets import Slider

# Ábra újra inicializálása csúszkákhoz
fig, ax = plt.subplots(figsize=(6,12))
plt.subplots_adjust(bottom=0.20)  # hely a csúszkáknak

# Kezdeti hullámfüggvények kirajzolása
lines = []
for i in range(num_states):
    line, = ax.plot(x, psi[:,i]+1.0*i, label=f"n={i+1}, E={E_numerical_eV[i]:.2f} eV")
    lines.append(line)

ax.set_xlabel("x(m)")
ax.set_ylabel("ψ")
ax.grid(True)
ax.legend()

#slideok
ax_V0   = plt.axes([0.15, 0.15, 0.7, 0.03])
ax_sigma= plt.axes([0.15, 0.10, 0.7, 0.03])


slider_V0   = Slider(ax_V0, "V0 (eV)", 0, 20000, valinit=V0/eV)
slider_sigma= Slider(ax_sigma, "sigma (L)", 0.01, 0.3, valinit=sigma/L)

#függvény a csúszkákhoz
def update(val):
    V0_new = slider_V0.val * eV
    sigma_new = slider_sigma.val * L

    # új potenciál és Hamilton
    V_int_new = V0_new * np.exp(-(x_int - x0)**2 / (2 * sigma_new**2))
    V_new = np.diag(V_int_new)
    H_new = T + V_new
    eigvals_new, eigvecs_new = la.eigh(H_new)
    E_new = eigvals_new[:num_states]/eV
    psi_int_new = eigvecs_new[:, :num_states]
    psi_new = np.zeros((N+2, num_states))
    for i in range(num_states):
        psi_int_new[:,i] /= np.sqrt(np.sum(psi_int_new[:,i]**2))
        psi_new[1:-1,i] = psi_int_new[:,i]

        # frissítés a ploton
        lines[i].set_ydata(psi_new[:,i] + 1.0*i)
        lines[i].set_label(f"n={i+1}, E={E_new[i]:.2f} eV")
    ax.legend()
    fig.canvas.draw_idle()

# Csúszkák
slider_V0.on_changed(update)
slider_sigma.on_changed(update)


plt.xlabel("x(m)")
plt.ylabel("ψ")
plt.legend()
plt.grid(True)
plt.tight_layout()

#
def energy(N_list):
    E_levels = [[]for _ in range(num_states)]


    for N_test in N_list:

        x = np.linspace(0, L, N_test + 2)
        x_int = x[1:-1]
        dx = x_int[1] - x_int[0]

        # Potenciál a jelenlegi paraméterekkel (slider V0 és sigma szerint)
        V_int = V0 * np.exp(-(x_int - x0)**2 / (2 * sigma**2))
        V = np.diag(V_int)

        # Második derivált mátrix
        diag = np.full(N_test, -2.0)
        off  = np.full(N_test - 1, 1.0)
        D2 = (np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)) / dx**2

        # Kinetikus energia operátor
        T = -(hvonas**2) / (2*m_e) * D2

        # Hamilton
        H = T + V

        eigvals, eigvecs = la.eigh(H)
        for n in range(num_states):
            E_levels[n].append(eigvals[n] / eV)


    return np.array(E_levels)

#N értékek amiken végigmegyünk
N_values = np.arange(20, 400, 20)

E_levels=energy(N_values)

#Plot
plt.figure(figsize=(7,5))

for n in range(num_states):
    plt.plot(N_values, E_levels[n],'-', label=f"n={n+1}")

plt.xlabel("Kvadratúra pontok száma N")
plt.ylabel("Energia (eV)")
plt.title("Konvergencia: E(N) → pontos energia")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()



