# magmats

[![CI](https://github.com/Alisama20/magmats/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/magmats/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/magmats)](https://pypi.org/project/magmats/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**From exchange constants to the properties of a magnet: Curie temperature, magnetization and magnetic cooling, in real units and with errors.**

Calculations of electrons give the exchange between two atoms. A designer needs to know at what temperature the magnet stops working, or how many degrees it cools a refrigerator. `magmats` goes from the first to the second with a Monte Carlo simulation of the spins, in a few lines of Python.

<img width="860" alt="Magnetization of cobalt, iron, gadolinium and chromium triiodide against temperature. It falls to zero at the measured Curie temperatures" src="docs/images/magnetization.png">

- **Materials** ready to use: iron, cobalt, nickel, gadolinium and a layer of CrI₃, with the source of each constant.
- **Your own material**: any crystal or layer, with exchange by shells or by vectors, anisotropy and field.
- **Curie temperature** without a guess and with its error.
- **Magnetic cooling**: change of entropy, rise of the temperature and refrigerant capacity.
- **Tested** against exact results: Onsager, Fisher, Langevin and all the states of small blocks.

The loops are compiled with Numba and run in parallel. With nine threads the Curie temperature of CrI₃ takes 10 seconds, and the one of iron, with 144 neighbours for each atom, one minute.

## Installation

```bash
pip install magmats
```

## Quick start

At what temperature does a layer of CrI₃ stop being a magnet? The constants come from first principles, and the measured value is 45 K:

```python
from magmats import chromium_triiodide, curie_temperature

found = curie_temperature(chromium_triiodide(), seed=1)
found.temperature, found.error  # 44.3 and 0.05
```

Magnetization at some temperatures and fields:

```python
from magmats import iron, simulate

run = simulate(iron(), temperatures=[300, 900, 1200], field=0, size=8, seed=1)
run.magnetization  # Bohr magnetons for each atom: 1.99, 1.25 and 0.26
run.magnetization_error
```

Your own material:

```python
from magmats import Material, bcc

alloy = Material(
    "my alloy",
    bcc(2.9),  # side of the cube in angstrom
    exchange=[20, 5],  # first and second neighbours, in meV
    moment=2.1,  # Bohr magnetons
    mass=56,  # grams for each mole of magnetic atoms
)
curie_temperature(alloy, seed=1).temperature  # 579 K
```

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

## Magnetic domains

`simulate` can start from the spins of another simulation. Here a hot layer of CrI₃ gets cold at once, and domains appear and grow:

<img width="860" alt="Four pictures of a layer of chromium triiodide: random spins, small domains, and larger ones" src="docs/images/domains.png">

## Accuracy

| Curie temperature | `magmats` | Known | Source |
|---|---|---|---|
| Ising model, square | 2.2632(14) | 2.2692 | exact [1] |
| Ising model, honeycomb | 1.5160(10) | 1.5187 | exact [2] |
| Ising model, cubic | 4.4924(16) | 4.5115 | simulation [3] |
| Vectors, simple cubic | 1.4387(6) | 1.4429 | simulation [4] |
| Vectors, body-centred cubic | 2.0500(14) | 2.0542 | simulation [4] |
| Iron, constants from [5] | 1047.7(6) K | 1044 K | measurement |
| Cobalt, constants from [5] | 1389.1(7) K | 1388 K | measurement |
| Nickel, constants from [5] | 331.7(2) K | 624 K | measurement |
| Layer of CrI₃, constants from [6] | 44.34(5) K | 45 K | measurement [7] |

The number in brackets is the error of the last digits. In the models the exchange is one. The first five rows show the error of the program: the result is 0.2 % to 0.4 % low, because the blocks are small. The others show the error of the model. In nickel the constants are not good, and the authors of [5] find the same.

| Gadolinium, maximum change of entropy | `magmats` | Measured [8] |
|---|---|---|
| 0 to 1 T | 2.9 J/(kg K) | 2.8 J/(kg K) |
| 0 to 2 T | 4.7 J/(kg K) | 5.1 J/(kg K) |
| 0 to 5 T | 8.8 J/(kg K) | 10.2 J/(kg K) |

These blocks have 16000 atoms (`size=20`). The result at 5 T is 14 % low. Another simulation with spins only also gives less than the measurement at 2 T, 4.5 J/(kg K), and its authors explain the difference with the movement of the atoms [9].

The table of the Curie temperatures is from [`curie.py`](benchmarks/curie.py).

## Limits

- The spins are classical vectors. At low temperature the magnetization of a real material falls more slowly than here.
- All the magnetic atoms are equal: no alloys of two magnetic elements and no antiferromagnets yet.
- The number of steps is not a time. For the dynamics of the spins use [VAMPIRE](https://vampire.york.ac.uk/), [Spirit](https://spirit-code.github.io/), [UppASD](https://github.com/UppASD/UppASD) or [Sunny](https://github.com/SunnySuite/Sunny.jl).
- There is no force between dipoles, so the size of the domains is not the one of a real layer.

## Examples

[`magnetization.py`](examples/magnetization.py), [`cooling.py`](examples/cooling.py) and [`domains.py`](examples/domains.py) make the pictures of this page. They need Matplotlib: `pip install "magmats[examples]"`.

[The method](docs/method.md) explains the equations and the algorithms.

## Contributing

Bugs, questions and new materials are welcome in the [issues](https://github.com/Alisama20/magmats/issues). A new material needs the source of its constants. See [CONTRIBUTING.md](CONTRIBUTING.md).

## References

1. L. Onsager, *Physical Review* **65**, 117 (1944).
2. R. M. F. Houtappel, *Physica* **16**, 425 (1950).
3. A. M. Ferrenberg, J. Xu and D. P. Landau, *Physical Review E* **97**, 043301 (2018).
4. K. Chen, A. M. Ferrenberg and D. P. Landau, *Physical Review B* **48**, 3249 (1993).
5. M. Pajda, J. Kudrnovský, I. Turek, V. Drchal and P. Bruno, *Physical Review B* **64**, 174402 (2001).
6. D. Torelli and T. Olsen, *2D Materials* **6**, 015028 (2018).
7. B. Huang et al., *Nature* **546**, 270 (2017).
8. N. T. M. Duc, H. Srikanth and M.-H. Phan, *Science and Technology of Advanced Materials* **26**, 2546287 (2025).
9. L. Patra and B. Liao, *Physical Review Letters* **131**, 066703 (2023).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Computational Methods in Non-Linear Physics* — Master's Degree in Physics and Mathematics (Fisymat), University of Granada, Spain.

## License

[MIT](LICENSE)
