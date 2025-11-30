# Dobozba zárt elektron 1D ben, potencialis E=0
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
from numpy import ndarray, dtype, float64

#Fizikai konstansok (SI)
hvonas=1.05457181e-34 #Js
m_e=9.1093837015e-31 #Kg
eV=1.602176634e-19  #J

#Paraméterrek
L=1.0e-12 #doboz hossza (m)
N=100 #ábrázolt pontok szama
num_states=19 #állapotok száma (n*pi)fázisú hullámfüggvény ahol n egész szám és őt adjuk meg

#derivalas
x=np.linspace(0,L,N+2)
x_int=x[1:-1]
dx=x_int[1]-x_int[0]

#matrix
diag=np.full(N,-2.0)
off=np.full(N-1,1.0)
D2=(np.diag(diag)+np.diag(off,1)+np.diag(off,-1)) /dx**2

#Kinetikus energia operátora
T=-(hvonas**2) / (2*m_e) *D2

#Sajátérték probléma megoldfása
eigvals, eigvecs=la.eigh(T)

#kiválasztjuk az első numstates
E_numerical_J=eigvals[:num_states]
E_numerical_eV=E_numerical_J /eV
psi_int=eigvecs[:,:num_states]

#normalizálás
psi=np.zeros((N+2, num_states))
for i in range(num_states):
    norm=np.sqrt(np.sum(np.abs(psi_int[:,i])**2)*dx)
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
plt.figure(figsize=(8,20))
for i in range(num_states):
    plt.plot(x,psi[:,i]+E_numerical_eV[i], label=f"n={i+1}, E={E_numerical_eV[i]:4f}eV")
plt.xlabel("x(m)")
plt.ylabel("ψ(x) / E (eV)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



