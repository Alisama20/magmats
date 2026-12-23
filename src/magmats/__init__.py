"""Magnetic materials: from exchange constants to Curie temperature, magnetization and cooling."""

from .analysis import Cooling, Curie, calibrate, cooling, curie_temperature
from .crystal import (
    Bond,
    Crystal,
    bcc,
    chain,
    cubic,
    fcc,
    garnet,
    hcp,
    honeycomb,
    square,
    triangular,
)
from .files import read_tb2j
from .material import (
    BOLTZMANN,
    MAGNETON,
    Material,
    Order,
    chromium_triiodide,
    cobalt,
    film,
    gadolinium,
    iron,
    nickel,
    yttrium_iron_garnet,
)
from .simulate import Simulation, simulate

__version__ = "0.2.0"

__all__ = [
    "BOLTZMANN",
    "MAGNETON",
    "Bond",
    "Cooling",
    "Crystal",
    "Curie",
    "Material",
    "Order",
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
    "film",
    "gadolinium",
    "garnet",
    "hcp",
    "honeycomb",
    "iron",
    "nickel",
    "read_tb2j",
    "simulate",
    "square",
    "triangular",
    "yttrium_iron_garnet",
]
