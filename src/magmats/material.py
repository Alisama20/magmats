"""Magnetic materials: a crystal, its exchange constants and its moments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from .crystal import Crystal, bcc, fcc, hcp, honeycomb, neighbour_table, star

BOLTZMANN: Final = 0.08617333262
"""Boltzmann constant in meV/K. An exchange of this size gives temperatures in units of it."""
MAGNETON: Final = 0.05788381806
"""Bohr magneton in meV/T."""
GAS: Final = 8.314462618
"""Gas constant in J/(mol K)."""
_RYDBERG = 13.605693123  # meV in a thousandth of a rydberg

Exchange = Sequence[float] | Mapping[tuple[float, float, float], float]


@dataclass(frozen=True)
class Material:
    r"""A magnetic material with one kind of magnetic atom.

    The spins are unit vectors :math:`e_i` and the energy is

    .. math:: E = -\sum_{i<j} J_{ij}\,(e_i^x e_j^x + e_i^y e_j^y + a\,e_i^z e_j^z)
              - K \sum_i (e_i^z)^2 - \mu B \sum_i e_i^z .

    Each pair is counted once.

    Parameters
    ----------
    name
        Name of the material.
    crystal
        Positions of the magnetic atoms.
    exchange
        Exchange :math:`J` in meV. A list has one value for each shell of neighbours. In a cubic
        crystal it can also be a dictionary from vectors, in units of the side of the cube, to
        values. Each vector then stands for all the equivalent ones.
    moment
        Magnetic moment :math:`\mu` of each atom in Bohr magnetons.
    anisotropy
        Energy :math:`K` in meV for each atom. If it is positive the axis z is easy.
    axial
        Ratio :math:`a` between the exchange of the component z and the one of the others.
    ising
        The spins only point up or down.
    mass
        Mass of the material in grams for each mole of magnetic atoms.
    debye
        Debye temperature in kelvin, for the heat of the lattice.
    atoms
        Number of atoms of any kind for each magnetic one.

    Examples
    --------
    >>> round(iron().mean_field)
    1415
    """

    name: str
    crystal: Crystal
    exchange: Exchange = field(hash=False)
    moment: float = 1.0
    anisotropy: float = 0.0
    axial: float = 1.0
    ising: bool = False
    mass: float | None = None
    debye: float | None = None
    atoms: float = 1.0

    def __post_init__(self) -> None:
        values = self.exchange.values() if isinstance(self.exchange, Mapping) else self.exchange
        if not len(self.exchange) or not np.all(np.isfinite(list(values))):
            raise ValueError("the material needs at least one exchange constant")
        if isinstance(self.exchange, Mapping):
            vectors = np.array(self.crystal.vectors)
            if not (
                vectors.shape == (3, 3)
                and np.allclose(vectors, vectors[0, 0] * np.eye(3))
                and vectors[0, 0] > 0
            ):
                raise ValueError("exchange by vectors needs a cubic cell")
        for name in ("moment", "mass", "debye", "atoms"):
            value = getattr(self, name)
            if value is not None and not value > 0:
                raise ValueError(f"{name} has to be positive")

    def bonds(self) -> list[tuple[float, int, float]]:
        """Distance in angstrom, number of neighbours and exchange in meV of each shell."""
        if isinstance(self.exchange, Mapping):
            side = self.crystal.vectors[0][0]
            return [
                (side * float(np.linalg.norm(vector)), len(star(vector)), float(value))
                for vector, value in self.exchange.items()
            ]
        shells = self.crystal.shells(len(self.exchange))
        return [
            (distance, number, float(value))
            for (distance, number), value in zip(shells, self.exchange, strict=True)
        ]

    @property
    def mean_field(self) -> float:
        """Curie temperature in kelvin if each spin only sees the mean of the others.

        It is always too high. Far above the transition, the susceptibility of the material
        points to this temperature.
        """
        total = sum(number * value for _, number, value in self.bonds()) / BOLTZMANN
        easy = max(self.axial, 1.0)
        return total * (self.axial if self.ising else easy / 3)

    @property
    def entropy_unit(self) -> float:
        """Entropy of one Boltzmann constant for each magnetic atom, in J/(kg K)."""
        if self.mass is None:
            raise ValueError("the material needs its mass to give values for each kilogram")
        return 1000 * GAS / self.mass

    def table(
        self, shape: Sequence[int]
    ) -> tuple[NDArray[np.int32], NDArray[np.float64], NDArray[np.float64]]:
        """Neighbours, and exchange in kelvin across and along the axis z."""
        if isinstance(self.exchange, Mapping):
            side = self.crystal.vectors[0][0]
            bonds = [
                (np.array(vector, dtype=float) * side, value)
                for vector, value in self.exchange.items()
            ]
            neighbours, values = neighbour_table(self.crystal, shape, bonds, cubic=True)
        else:
            shells = [(distance, value) for distance, _, value in self.bonds()]
            neighbours, values = neighbour_table(self.crystal, shape, shells, cubic=False)
        values = values / BOLTZMANN
        return neighbours, values * (0.0 if self.ising else 1.0), values * self.axial

    def scaled(self, factor: float) -> Material:
        """Return the same material with all its energies multiplied by a number."""
        if isinstance(self.exchange, Mapping):
            exchange: Exchange = {key: value * factor for key, value in self.exchange.items()}
        else:
            exchange = [value * factor for value in self.exchange]
        return replace(self, exchange=exchange, anisotropy=self.anisotropy * factor)


def _pajda(
    values: Mapping[tuple[float, float, float], float],
) -> dict[tuple[float, float, float], float]:
    """Change constants in mRy that count each pair twice, as in the paper, to meV and once."""
    return {vector: 2 * _RYDBERG * value for vector, value in values.items()}


def iron() -> Material:
    """Return iron, with the exchange of ten shells from first principles.

    M. Pajda, J. Kudrnovský, I. Turek, V. Drchal and P. Bruno, *Physical Review B* **64**, 174402
    (2001).
    """
    exchange = {
        (0.5, 0.5, 0.5): 1.432, (1, 0, 0): 0.815, (1, 1, 0): -0.016, (1.5, 0.5, 0.5): -0.126,
        (1, 1, 1): -0.146, (2, 0, 0): 0.062, (1.5, 1.5, 0.5): 0.001, (2, 1, 0): 0.015,
        (2, 1, 1): -0.032, (1.5, 1.5, 1.5): 0.187,
    }  # fmt: skip
    return Material("iron", bcc(2.866), _pajda(exchange), 2.22, mass=55.845, debye=470)


def cobalt() -> Material:
    """Return cobalt with cubic cells, with the exchange of ten shells of Pajda et al. (2001)."""
    exchange = {
        (0.5, 0.5, 0): 1.085, (1, 0, 0): 0.110, (1, 0.5, 0.5): 0.116, (1, 1, 0): -0.090,
        (1.5, 0.5, 0): 0.026, (1, 1, 1): 0.043, (1.5, 1, 0.5): -0.024, (2, 0, 0): 0.012,
        (1.5, 1.5, 0): 0.026, (2, 0.5, 0.5): 0.006,
    }  # fmt: skip
    return Material("cobalt", fcc(3.544), _pajda(exchange), 1.72, mass=58.933, debye=445)


def nickel() -> Material:
    """Return nickel, with the exchange of ten shells of Pajda et al. (2001).

    The Curie temperature of these constants is about half of the real one, also in the paper.
    """
    exchange = {
        (0.5, 0.5, 0): 0.206, (1, 0, 0): 0.006, (1, 0.5, 0.5): 0.026, (1, 1, 0): 0.012,
        (1.5, 0.5, 0): 0.003, (1, 1, 1): -0.003, (1.5, 1, 0.5): 0.007, (2, 0, 0): -0.001,
        (1.5, 1.5, 0): -0.011, (2, 0.5, 0.5): 0.001,
    }  # fmt: skip
    return Material("nickel", fcc(3.524), _pajda(exchange), 0.616, mass=58.693, debye=450)


def gadolinium(curie: float = 293.0) -> Material:
    """Return gadolinium, with exchange between nearest neighbours that gives a Curie temperature.

    The ratio between both comes from a simulation of this package.
    """
    exchange = [BOLTZMANN * curie / 3.176]
    return Material("gadolinium", hcp(3.636, 5.783), exchange, 7.55, mass=157.25, debye=200)


def chromium_triiodide() -> Material:
    """Return one layer of CrI3, with the constants of Torelli and Olsen.

    D. Torelli and T. Olsen, *2D Materials* **6**, 015028 (2018).
    """
    spin = 1.5
    exchange, axial, single = 3.25, 0.22, 0.056
    return Material(
        "chromium triiodide", honeycomb(6.87), [exchange * spin**2], 3.0, single * spin**2,
        (exchange + axial) / exchange, mass=432.71, atoms=4,
    )  # fmt: skip
