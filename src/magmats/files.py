"""Materials from the files of other programs."""

from __future__ import annotations

import re
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

from .crystal import Bond, Crystal
from .material import Material

_ANIONS = {"N", "O", "F", "S", "Cl", "Se", "Br", "Te", "I"}
_NUMBER = r"[-+]?\d+\.\d*(?:[eE][-+]?\d+)?"
_ATOM = re.compile(rf"^\s*([A-Za-z]+\d+)((?:\s+{_NUMBER}){{5,7}})\s*$", re.MULTILINE)
_BOND = re.compile(
    rf"^\s*(\w+)\s+(\w+)\s+\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)\s*({_NUMBER})\s+\(", re.MULTILINE
)


_VECTOR = re.compile(rf"DMI:\s*\(\s*({_NUMBER})\s+({_NUMBER})\s+({_NUMBER})\s*\)")


def read_tb2j(path: str | PathLike[str], *, dmi: bool = False, **options: Any) -> Material:
    r"""Read the exchange that TB2J calculates from first principles.

    TB2J counts each pair of atoms twice, and this package once, so the constants here are two
    times the ones of the file. The spins are unit vectors in both. The symmetric anisotropic
    exchange is not read. If the file has no exchange in a direction, the material is a layer.

    Parameters
    ----------
    path
        File ``exchange.out`` of TB2J.
    dmi
        Whether to read also the vectors of the Dzyaloshinskii-Moriya exchange. They have the
        noise of the calculation, and even weak ones can turn the order into a long spiral.
    options
        Attributes of `Material` that are not in the file, such as ``anisotropy`` or ``mass``.
        They can also change ``moment`` or ``name``.

    References
    ----------
    X. He, N. Helbig, M. J. Verstraete and E. Bousquet, *Computer Physics Communications*
    **264**, 107938 (2021).

    Examples
    --------
    >>> read_tb2j("examples/data/BiFeO3.out").order.name
    'antiferromagnet'
    """
    text = Path(path).read_text(encoding="utf8", errors="replace")
    head, found, tail = text.partition("\nExchange:")
    cell = re.search(rf"Cell \(Angstrom\):\s*\n((?:\s*{_NUMBER}){{9}})", head)
    if not found or cell is None:
        raise ValueError(f"{path} is not a file exchange.out of TB2J")
    vectors = np.array(cell[1].split(), dtype=float).reshape(3, 3)
    atoms = {name: np.array(numbers.split(), dtype=float) for name, numbers in _ATOM.findall(head)}
    pairs, twists = {}, {}
    rows = list(_BOND.finditer(tail))
    ends = [row.start() for row in rows[1:]] + [len(tail)]
    for row, end in zip(rows, ends, strict=False):
        one, other, a, b, c, value = row.groups()
        pairs[one, other, (int(a), int(b), int(c))] = float(value)
        if dmi:
            found_vector = _VECTOR.search(tail, row.end(), end)
            if found_vector is None:
                raise ValueError(f"{path} has bonds without Dzyaloshinskii-Moriya exchange")
            twists[one, other, (int(a), int(b), int(c))] = np.array(
                found_vector.groups(), dtype=float
            )
    names = [name for name in atoms if any(name in pair[:2] for pair in pairs)]
    if not pairs or {name for pair in pairs for name in pair[:2]} != set(names):
        raise ValueError(f"{path} has bonds between unknown atoms, or no bonds")

    # A direction in which no bond goes to another cell is the one across a layer.
    used = np.flatnonzero(np.any([pair[2] for pair in pairs], axis=0)).tolist()
    if not used:
        raise ValueError("the bonds do not leave the cell")
    crystal_vectors = vectors[used]
    places = np.array([atoms[name][:3] for name in names])
    frame = Crystal(tuple(map(tuple, crystal_vectors)))._frame()
    crystal = Crystal(
        tuple(map(tuple, crystal_vectors)),
        tuple(map(tuple, places @ np.linalg.inv(frame))),
        tuple(names),
    )
    bonds = []
    for (one, other, where), value in pairs.items():
        bond = Bond(names.index(one), names.index(other), tuple(where[k] for k in used), 2 * value)
        back = pairs.get((other, one, (-where[0], -where[1], -where[2])))
        if back is not None and abs(back - value) > 0.01 * abs(value) + 1e-3:
            raise ValueError(f"the exchange of {one} and {other} depends on the direction")
        if back is None or bond[:3] < bond.reverse[:3]:
            if dmi:
                vector = twists[one, other, where]
                if back is not None:
                    vector = (vector - twists[other, one, (-where[0], -where[1], -where[2])]) / 2
                x, y, z = (2 * vector).tolist()
                bond = bond._replace(dmi=(x, y, z))
            bonds.append(bond)

    # Three numbers after the charge are the components of the moment, and one is its value.
    moments = {name: float(np.linalg.norm(atoms[name][4:])) for name in names}
    formula = "".join(
        f"{element}{number if number > 1 else ''}" for element, number in _formula(atoms).items()
    )
    values = {"moment": moments, "atoms": len(atoms) / len(names), "name": formula, **options}
    return Material(crystal=crystal, exchange=bonds, **values)


def _formula(atoms: dict[str, Any]) -> dict[str, int]:
    """Elements of a cell with the smallest numbers of atoms, and the anions at the end."""
    elements = sorted((name.rstrip("0123456789") for name in atoms), key=_ANIONS.__contains__)
    counts = {element: elements.count(element) for element in dict.fromkeys(elements)}
    divisor = int(np.gcd.reduce(list(counts.values())))
    return {element: count // divisor for element, count in counts.items()}
