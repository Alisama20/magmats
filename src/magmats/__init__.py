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
    palladium_iron_iridium,
    yttrium_iron_garnet,
)
from .quantum import magnons, quantum_temperatures
from .simulate import Simulation, simulate
from .textures import GroundState, ground_state, topological_charge

__version__ = "0.3.0"

__all__ = [
    "BOLTZMANN",
    "MAGNETON",
    "Bond",
    "Cooling",
    "Crystal",
    "Curie",
    "GroundState",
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
    "ground_state",
    "hcp",
    "honeycomb",
    "iron",
    "magnons",
    "nickel",
    "palladium_iron_iridium",
    "quantum_temperatures",
    "read_tb2j",
    "simulate",
    "square",
    "topological_charge",
    "triangular",
    "yttrium_iron_garnet",
]
