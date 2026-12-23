"""Magnetic materials: from exchange constants to Curie temperature, magnetization and cooling."""

from .analysis import Cooling, Curie, calibrate, cooling, curie_temperature
from .crystal import Crystal, bcc, chain, cubic, fcc, hcp, honeycomb, square, triangular
from .material import (
    BOLTZMANN,
    MAGNETON,
    Material,
    chromium_triiodide,
    cobalt,
    gadolinium,
    iron,
    nickel,
)
from .simulate import Simulation, simulate

__version__ = "0.1.0"

__all__ = [
    "BOLTZMANN",
    "MAGNETON",
    "Cooling",
    "Crystal",
    "Curie",
    "Material",
    "Simulation",
    "bcc",
    "calibrate",
    "chain",
    "chromium_triiodide",
    "cobalt",
    "cooling",
    "cubic",
    "curie_temperature",
    "fcc",
    "gadolinium",
    "hcp",
    "honeycomb",
    "iron",
    "nickel",
    "simulate",
    "square",
    "triangular",
]
