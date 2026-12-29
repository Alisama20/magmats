# magmats

[![CI](https://github.com/Alisama20/magmats/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/magmats/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/magmats)](https://pypi.org/project/magmats/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/magmats/blob/main/examples/magmats.ipynb)

**From exchange constants to the properties of a magnet: critical temperature, magnetization and magnetic cooling, in real units and with errors.**

Calculations of electrons give the exchange between two atoms. A designer needs to know at what temperature the magnet stops working, or how many degrees it cools a refrigerator. `magmats` goes from the first to the second with a Monte Carlo simulation of the spins, in a few lines of Python.

<img width="860" alt="Magnetization of cobalt, iron, gadolinium and chromium triiodide against temperature. It falls to zero at the measured Curie temperatures" src="docs/images/magnetization.png">

- **Any order**: ferromagnets, antiferromagnets, ferrimagnets and spirals. The program finds the order by itself.
- **Skyrmions**: Dzyaloshinskii-Moriya exchange, the state with the least energy, and its topological charge.
- **Real temperatures**: a correction with quantum spin waves for the magnetization, without parameters, and the energies of the waves.
- **From first principles**: it reads the files of [TB2J](https://github.com/mailhexu/TB2J).
- **Materials** ready to use: iron, cobalt, nickel, gadolinium, yttrium iron garnet, a layer of CrI₃ and a layer of iron with skyrmions, with the source of each constant.
- **Critical temperature** without a guess and with its error, for crystals, layers and films.
- **Magnetic cooling**: change of entropy, rise of the temperature and refrigerant capacity.
- **Compared with papers**: each result in the [table](#accuracy) has a reference.

The loops are compiled with Numba and run in parallel. With eight threads the Curie temperature of CrI₃ takes 10 to 20 seconds, and the one of iron, with 144 neighbours for each atom, one or two minutes.

## Installation

```bash
pip install magmats
```

## Quick start

At what temperature does a layer of CrI₃ stop being a magnet? The constants come from first principles, and the measured value is 45 K:

```python
from magmats import chromium_triiodide, curie_temperature

found = curie_temperature(chromium_triiodide(), seed=1)
found.temperature, found.error  # 44.4 and 0.04
```

Magnetization at some temperatures and fields:

```python
from magmats import iron, simulate

run = simulate(iron(), temperatures=[300, 900, 1200], field=0, size=8, seed=1)
run.magnetization  # Bohr magnetons for each atom: 1.99, 1.25 and 0.26
run.magnetization_error
```

From a file of TB2J, which calculates the exchange with the results of Siesta, VASP, Quantum ESPRESSO and other programs:

```python
from magmats import read_tb2j

ferrite = read_tb2j("examples/data/BiFeO3.out")
ferrite.order.name  # antiferromagnet
curie_temperature(ferrite, seed=1).temperature  # 863 K, and the measured value is 650 K
```

Your own material:

```python
from magmats import Material, bcc, film

alloy = Material(
    "my alloy",
    bcc(2.9),  # side of the cube in angstrom
    exchange=[20, 5],  # first and second neighbours, in meV
    moment=2.1,  # Bohr magnetons
    anisotropy=0.5,  # meV, with an easy axis z
    mass=56,  # grams for each mole of magnetic atoms
)
curie_temperature(alloy, seed=1).temperature  # 590 K
curie_temperature(film(alloy, cells=2), seed=1).temperature  # 386 K, in a film of 4 atomic layers
```

## Ferrimagnets

A crystal can have several kinds of atoms, each one with its moment and its exchange. In yttrium iron garnet, the material of many microwave devices, the iron atoms of two kinds have opposite moments:

```python
from magmats import yttrium_iron_garnet

run = simulate(yttrium_iron_garnet(), temperatures=300, size=4, seed=1)
run.sublattices  # Bohr magnetons for each atom: -3.97 and 3.60
```

<img width="560" alt="Moments of the two kinds of iron and of the whole crystal of yttrium iron garnet against temperature. They have opposite signs and end at 520 kelvin" src="docs/images/garnet.png">

## Magnetic cooling

A magnet gets hot in a field and cold without it. This makes refrigerators without gases, and the best temperature for them is close to the Curie temperature.

```python
from magmats import cooling, gadolinium

found = cooling(gadolinium(), temperatures=[260, 280, 294, 310, 340], field=2, seed=1)
found.entropy  # J/(kg K): -2.2, -3.3, -4.6, -3.4 and -0.9
found.rise  # K: 2.3, 3.5, 5.1, 4.3 and 1.6
found.capacity  # J/kg: 208
```

If you know the Curie temperature of a material from a measurement, but not its exchange, `calibrate` finds the exchange. This is how gadolinium works here.

<img width="700" alt="Change of entropy and rise of the temperature of gadolinium against temperature, for fields of 1, 2 and 5 tesla. The maximum is at the Curie temperature" src="docs/images/cooling.png">

## Spirals and skyrmions

Near a heavy metal, or in a crystal without a centre of symmetry, two neighbours prefer a small angle between them. This is the Dzyaloshinskii-Moriya exchange. The spins make a spiral, and in a field they can make skyrmions: small round knots that are candidates for memories.

```python
from magmats import ground_state, palladium_iron_iridium

layer = palladium_iron_iridium()  # one layer of iron on iridium, with palladium on top
layer.order.name, layer.order.period  # a spiral with a turn in 47 angstrom

found = ground_state(layer, field=2.3, size=35, seed=1)
found.charge  # -3: there are three skyrmions in the block
```

<img width="860" alt="Three pictures of a layer of iron. Without a field there are stripes, at 2.3 tesla there is a lattice of round skyrmions, and at 3.5 tesla there is a skyrmion alone in a layer that points up" src="docs/images/skyrmions.png">

For your own material, give the length of the vectors: `Material("my layer", triangular(2.7), exchange=[10], moment=3, anisotropy=0.5, dmi=[3])`. `read_tb2j("exchange.out", dmi=True)` reads them from a file. The temperature where a spiral ends comes from `curie_temperature`, as in the other magnets.

## Real temperatures

A classical spin can turn by any small angle, so a cold simulation has too much disorder. `quantum_temperatures` counts the quantum spin waves of the material, and gives the real temperature that has the order of each simulation. This is EuO, with constants from neutrons and spins of 7/2:

```python
from magmats import BOLTZMANN, fcc, quantum_temperatures

exchange = [1.25 * BOLTZMANN * 3.5**2, 0.25 * BOLTZMANN * 3.5**2]  # J S^2, in meV
oxide = Material("EuO", fcc(5.14), exchange, moment=7)

run = simulate(oxide, temperatures=[9, 26, 47], size=12, seed=1)
run.order  # 0.94, 0.81 and 0.53 of the largest magnetization
quantum_temperatures(run)  # 22.2, 40.9 and 62.6 K
```

<img width="860" alt="Left: magnetization of EuO against temperature. The line of quantum_temperatures goes through the measurements, and the one of the classical spins is below them. Right: the twenty spin waves of yttrium iron garnet, between 0 and 90 millielectronvolts" src="docs/images/quantum.png">

There is nothing to fit: the line on the left comes from the two exchange constants. On the right are the energies of the spin waves of yttrium iron garnet, from `magnons`.

## Magnetic domains

`simulate` can start from the spins of another simulation. Here a hot layer of CrI₃ gets cold at once, and domains appear and grow:

<img width="860" alt="Four pictures of a layer of chromium triiodide: random spins, small domains, and larger ones" src="docs/images/domains.png">

## Accuracy

| Critical temperature | `magmats` | Known | Source of the known value |
|---|---|---|---|
| Ising model, square | 2.2628(14) | 2.2692 | exact [1] |
| Ising model, honeycomb | 1.5174(10) | 1.5187 | exact [2] |
| Ising model, cubic | 4.4931(15) | 4.5115 | simulation [3] |
| Ising model, film of 2 layers | 3.2005(19) | 3.2076 | simulation [4] |
| Ising model, film of 4 layers | 3.8745(26) | 3.8701 | simulation [4] |
| Vectors, simple cubic | 1.4404(9) | 1.4429 | simulation [5] |
| Vectors, body-centred cubic | 2.0462(10) | 2.0542 | simulation [5] |
| Opposite vectors, simple cubic | 1.4408(11) | 1.4429 | the same, by symmetry |
| SrMnO₃, constants from [6] | 247.2(1) K | about 240 K | simulation [6] |
| Yttrium iron garnet, constants from [7] | 514.6(7) K | 520 K | simulation [7] |

These rows have the same constants as the known value, so they show the error of the program. In the models the exchange is one. The number in brackets is the error of the last digits. The results of the models are within 0.5 %, and most of them are low because the blocks are small.

| Critical temperature | `magmats` | Measured |
|---|---|---|
| Iron, constants from [8] | 1048.7(6) K | 1044 K [8] |
| Cobalt, constants from [8] | 1388.7(7) K | 1388 K [8] |
| Nickel, constants from [8] | 331.7(2) K | 624 K [8] |
| Layer of CrI₃, constants from [9] | 44.36(4) K | 45 K [10] |
| Yttrium iron garnet, constants from [7] | 514.6(7) K | 559 K [7] |
| BiFeO₃, constants from neutrons [11] | 577.3(4) K | 650 K [11] |
| BiFeO₃, constants from first principles [6] | 863.2(5) K | 650 K [11] |

These rows show the error of the constants and of the model. In nickel the constants are not good, and the authors of [8] find the same. With the constants from neutrons I use S(S + 1) as the square of the length of the spin, and [the method](docs/method.md#energy) explains it. With S² the result is 412 K.

| Gadolinium, maximum change of entropy | `magmats` | Measured [12] |
|---|---|---|
| 0 to 1 T | 2.9 J/(kg K) | 2.8 J/(kg K) |
| 0 to 2 T | 4.7 J/(kg K) | 5.1 J/(kg K) |
| 0 to 5 T | 8.8 J/(kg K) | 10.2 J/(kg K) |

These blocks have 16000 atoms (`size=20`). The result at 5 T is 14 % low. Another simulation with spins only also gives less than the measurement at 2 T, 4.5 J/(kg K), and its authors explain the difference with the movement of the atoms [13].

The critical temperatures are from [`curie.py`](benchmarks/curie.py).

| Spirals and skyrmions | `magmats` | Known | Source of the known value |
|---|---|---|---|
| Layers of triangles with opposite spins, critical temperature | 0.9520(9) | 0.957 | simulation [14] |
| Ba₃NbFe₃Si₂O₁₄, cells in one turn | 7.01 | 7 | measured [15] |
| Ba₃NbFe₃Si₂O₁₄, critical temperature with S(S + 1) | 27.4 K | 27 K | measured [15] |
| The same | 27.4 K | 21 K | simulation [15] |
| BiFeO₃, length of one turn, constants from [6] | 161 nm | 62 nm | measured [16] |
| Iron on iridium, length of one turn | 4.68 nm | 4.5 nm | simulation [17] |
| Iron on iridium, field of the first skyrmions | 1.80 T | 1.6 T | simulation [17] |
| Iron on iridium, field without skyrmions | 3.00 T | 2.6 T | simulation [17] |
| Iron on iridium, maximum of the heat capacity | 215(1) K | 214 K | simulation [17] |

In Ba₃NbFe₃Si₂O₁₄ I do not get the temperature of the other simulation with the same constants, 21 K, and I do not know why. In MnO and NiO the two programs agree within 3 %. In the layer of iron, the vector in [17] has two digits, and the fields change a lot with it: with 3 % less, the second one is 2.7 T. These rows are from [`spirals.py`](benchmarks/spirals.py).

| Critical temperature of insulators, with S(S + 1) | `magmats` | Other simulation | Measured |
|---|---|---|---|
| EuO | 70.23(5) K | 70 K [18] | 69 K [18] |
| EuS | 15.27(2) K | 15.3 K [18] | 16.2 K [18] |
| MnF₂ | 69.35(9) K | 69 K [18] | 67.7 K [18] |
| MnO | 117.8(2) K | 114 K [15] | 120 K [15] |
| NiO | 635(1) K | 620 K [15] | 525 K [15] |

The constants are the ones of the other simulation.

| Magnetization, mean difference with the measurement | `quantum_temperatures` | Classical |
|---|---|---|
| EuO, in kelvin [19] | 0.020 | 0.055 |
| EuS, in kelvin [19] | 0.071 | 0.104 |
| Gadolinium, against T / Tc [20] | 0.014 | 0.032 |
| Iron, against T / Tc [20] | 0.071 | 0.127 |
| Cobalt, against T / Tc [20] | 0.036 | 0.111 |
| Nickel, against T / Tc [20] | 0.027 | 0.113 |

The largest magnetization is one. In EuO the difference is below 0.03 up to 60 K, and it grows to 0.09 near the critical temperature, because mine is 1 K higher. In EuS mine is 1.3 K lower than the one of that sample. Iron is the worst of the metals, as in the fits of [20], because its measured curve is flatter. The curves of the metals are fits to the measurements with an error below 3 %.

| Stiffness of the spin waves | `magmats` | Known | Source of the known value |
|---|---|---|---|
| Yttrium iron garnet | 520 meV Å² | 533 and 580(60) meV Å² | measured [21] |
| Cobalt, constants from [8] | 668 meV Å² | 663(6) meV Å² | calculation [8] |
| Iron, constants from [8] | 341 meV Å² | 250(7) meV Å² | calculation [8] |
| Nickel, constants from [8] | 598 meV Å² | 756(29) meV Å² | calculation [8] |

In the metals this package has ten shells of neighbours, and the calculation has many more. The stiffness needs them, and the critical temperature does not. These rows are from [`quantum.py`](benchmarks/quantum.py).

## Limits

- The spins are classical vectors. `quantum_temperatures` corrects the magnetization, but not the heat capacity or the magnetic cooling.
- In metals the spin is not a fixed number, and the correction is only good for the shape of the curve.
- The block has a whole number of turns of a spiral, so the length of the spiral does not change with the temperature or the field. To find the best length, compare the energies of several blocks.
- `ground_state` gives the best of its copies. With many states of almost the same energy, there can be a better one.
- `read_tb2j` does not read the symmetric anisotropic exchange.
- The atoms have fixed places, so there are no random alloys yet.
- The number of steps is not a time. For the dynamics of the spins use [VAMPIRE](https://vampire.york.ac.uk/), [Spirit](https://spirit-code.github.io/), [UppASD](https://github.com/UppASD/UppASD) or [Sunny](https://github.com/SunnySuite/Sunny.jl).
- There is no force between dipoles, so the size of the domains is not the one of a real layer.

## Examples

The [notebook](examples/magmats.ipynb) has a short tour, and it also works [in the browser](https://colab.research.google.com/github/Alisama20/magmats/blob/main/examples/magmats.ipynb). [`magnetization.py`](examples/magnetization.py), [`garnet.py`](examples/garnet.py), [`cooling.py`](examples/cooling.py), [`skyrmions.py`](examples/skyrmions.py), [`quantum.py`](examples/quantum.py) and [`domains.py`](examples/domains.py) make the pictures of this page. They need Matplotlib: `pip install "magmats[examples]"`.

[The method](docs/method.md) explains the equations and the algorithms.

## Contributing

Bugs, questions and new materials are welcome in the [issues](https://github.com/Alisama20/magmats/issues). A new material needs the source of its constants. See [CONTRIBUTING.md](CONTRIBUTING.md).

## References

1. L. Onsager, *Physical Review* **65**, 117 (1944).
2. R. M. F. Houtappel, *Physica* **16**, 425 (1950).
3. A. M. Ferrenberg, J. Xu and D. P. Landau, *Physical Review E* **97**, 043301 (2018).
4. Y. Laosiritaworn, J. Poulter and J. B. Staunton, *Physical Review B* **70**, 104413 (2004).
5. K. Chen, A. M. Ferrenberg and D. P. Landau, *Physical Review B* **48**, 3249 (1993).
6. X. He, N. Helbig, M. J. Verstraete and E. Bousquet, *Computer Physics Communications* **264**, 107938 (2021).
7. J. Barker and G. E. W. Bauer, *Physical Review Letters* **117**, 217201 (2016).
8. M. Pajda, J. Kudrnovský, I. Turek, V. Drchal and P. Bruno, *Physical Review B* **64**, 174402 (2001).
9. D. Torelli and T. Olsen, *2D Materials* **6**, 015028 (2018).
10. B. Huang et al., *Nature* **546**, 270 (2017).
11. J. Jeong et al., *Physical Review Letters* **108**, 077202 (2012).
12. N. T. M. Duc, H. Srikanth and M.-H. Phan, *Science and Technology of Advanced Materials* **26**, 2546287 (2025).
13. L. Patra and B. Liao, *Physical Review Letters* **131**, 066703 (2023).
14. V. T. Ngo and H. T. Diep, *Physical Review E* **78**, 031119 (2008).
15. V. R. Pavizhakumari and T. Olsen, *Physical Review B* **111**, 184403 (2025).
16. I. Sosnowska, T. Peterlin-Neumaier and E. Steichele, *Journal of Physics C* **15**, 4835 (1982).
17. M. Böttcher, S. Heinze, S. Egorov, J. Sinova and B. Dupé, *New Journal of Physics* **20**, 103014 (2018).
18. A. El Mendili and M. E. Zhitomirsky, [arXiv:2602.16501](https://arxiv.org/abs/2602.16501) (2026).
19. I. Kolokolov, V. S. L'vov and A. Pomyalov, *Physical Review B* **111**, 104433 (2025), with the measurements of L. Passell, O. W. Dietrich and J. Als-Nielsen, *Physical Review B* **14**, 4897 (1976).
20. R. F. L. Evans, U. Atxitia and R. W. Chantrell, *Physical Review B* **91**, 144425 (2015).
21. Y. Nambu and S. Shamoto, *Journal of the Physical Society of Japan* **90**, 081002 (2021).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Computational Methods in Non-Linear Physics* — Master's Degree in Physics and Mathematics (Fisymat), University of Granada, Spain.

## License

[MIT](LICENSE)
