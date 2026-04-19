# Ising-Model-Monte-Carlo

Monte Carlo simulation of the 2D Ising model using Metropolis and Glauber dynamics. Validates observables against exact analytical solutions (J = 0) and the Onsager exact solution (J ≠ 0). Implemented with Numba JIT compilation and parallelisation for performance.

## Repository structure

```
Ising-Model-Monte-Carlo/
├── notebooks/
│   ├── Ising_Model.ipynb          # Main notebook (Spanish)
│   └── Ising_Model_EN.ipynb       # English translation
├── figures/
│   ├── j0_observables_vs_T.png
│   ├── j0_relaxation_curves.png
│   ├── ising_observables_vs_T.png
│   ├── ising_spin_configurations.png
│   ├── ising_phase_transition_fine.png
│   └── evolucion_ising_T01.gif
├── .gitattributes
├── .gitignore
└── README.md
```

---

## Physical model

### Part 1 — Non-interacting spins (J = 0)

The Hamiltonian reduces to a sum of independent single-spin terms:

$$H = -h \sum_{i=1}^{N} s_i$$

Each spin $s_i = \pm 1$ is independent, giving exact analytical results:

| Observable | Exact formula |
|---|---|
| Magnetisation | $\langle m \rangle = \tanh(\beta h)$ |
| Energy per spin | $\langle u \rangle = -h \tanh(\beta h)$ |
| Susceptibility | $\chi/N = \beta \,\text{sech}^2(\beta h)$ |

Both **Metropolis** and **Glauber** dynamics are implemented and compared against these analytical predictions.

#### Acceptance probabilities

| Algorithm | $\pi(\Delta E)$ |
|---|---|
| Metropolis | $\min\!\left(1,\, e^{-\beta\Delta E}\right)$ |
| Glauber | $\dfrac{1}{1+e^{\beta\Delta E}}$ |

Both satisfy **detailed balance** with respect to the Boltzmann distribution, guaranteeing convergence to the same stationary state.

#### Observables vs temperature — J = 0

![J=0 observables](figures/j0_observables_vs_T.png)

*Magnetisation, energy per spin and susceptibility vs temperature for Metropolis (red circles) and Glauber (blue squares), compared with the exact analytical result (black line, h = 1).*

#### Relaxation curves

![Relaxation](figures/j0_relaxation_curves.png)

*Relaxation of the mean magnetisation from a fully ordered state ($m = 1$) towards equilibrium, at three temperatures (T = 0.1, 2.27, 4.0). Both algorithms converge to the same equilibrium value but with different relaxation rates.*

---

### Part 2 — Interacting Ising model (J ≠ 0)

The full 2D Ising Hamiltonian with nearest-neighbour interactions and periodic boundary conditions:

$$H = -J \sum_{\langle i,j \rangle} s_i s_j - h \sum_i s_i$$

When proposing a spin flip $s_k \to -s_k$, the local energy change is:

$$\Delta E = 2s_k \!\left(J \sum_{j \in \text{nn}(k)} s_j + h\right)$$

#### Comparison with the Onsager exact solution

For $h = 0$, Onsager (1944) derived the exact solution for the 2D Ising model. The critical temperature is:

$$T_c = \frac{2}{\ln(1 + \sqrt{2})} \approx 2.269$$

and the spontaneous magnetisation below $T_c$ follows:

$$\langle |m| \rangle = \left(1 - \sinh^{-4}\!\frac{2}{T}\right)^{1/8}$$

![Ising observables](figures/ising_observables_vs_T.png)

*Magnetisation and energy per spin (Metropolis simulation vs Onsager exact solution) and susceptibility $\chi/N$ showing a clear peak at $T_c \approx 2.269$ (vertical dashed line).*

#### Typical spin configurations

![Spin configurations](figures/ising_spin_configurations.png)

*Equilibrium spin configurations on a 40×40 lattice at six temperatures. Blue = spin +1, red = spin −1. At $T \ll T_c$ large ordered domains form; at $T \approx T_c$ scale-free fluctuations appear; at $T \gg T_c$ the lattice is fully disordered.*

#### Fine temperature sweep around $T_c$

![Phase transition](figures/ising_phase_transition_fine.png)

*Magnetisation and susceptibility from a fine sweep of 10 temperatures in $[2.1, 2.4]$. The susceptibility peak locates $T_c$ within the finite-size limited resolution.*

#### Evolution animation (T = 0.1)

![Ising evolution](figures/evolucion_ising_T01.gif)

*Evolution from a random initial state to an ordered ferromagnetic state at $T = 0.1 \ll T_c$. Left: spin configuration. Right: instantaneous magnetisation per spin.*

---

## Implementation

- **Language**: Python 3, Jupyter notebooks
- **Performance**: Numba `@njit` and `@njit(parallel=True)` with `prange` for multi-realisation averaging
- **Boundary conditions**: periodic (toroidal lattice)
- **Lattice**: 40×40 spins
- **Initialisation**: ordered ($T < 1.5$) or random ($T \geq 1.5$) to accelerate thermalisation
- **Observables**: magnetisation $\langle|m|\rangle$, energy per spin $\langle u\rangle$, susceptibility $\chi/N = \beta(\langle M^2\rangle - \langle|M|\rangle^2)/N$

---

## Author

**A. S. Amari Rabah**

Developed as part of the coursework for *Monte Carlo Methods and Statistical Physics* — Master's Degree in Physics: Radiation, Nanotechnology, Particles and Astrophysics, University of Granada, Spain.
