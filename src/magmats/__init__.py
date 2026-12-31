"""Magnetic materials: from exchange constants to Curie temperature, magnetization and cooling."""

from .analysis import Cooling, Curie, calibrate, cooling, curie_temperature, quantum_exchange
from .coercivity import CoerciveField, HardMagnet, coercive_field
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
    neodymium_iron_boron,
    nickel,
    palladium_iron_iridium,
    yttrium_iron_garnet,
)
from .permanent import PermanentMagnet, permanent_magnet
from .quantum import magnons, quantum_temperatures
from .rare_earth import RareEarthMagnet, rare_earth_magnet
from .simulate import Simulation, simulate
from .textures import GroundState, ground_state, topological_charge

__version__ = "0.7.0"

__all__ = [
    "BOLTZMANN",
    "MAGNETON",
    "Bond",
    "CoerciveField",
    "Cooling",
    "Crystal",
    "Curie",
    "GroundState",
    "HardMagnet",
    "Material",
    "Order",
    "PermanentMagnet",
    "RareEarthMagnet",
    "Simulation",
    "bcc",
    "calibrate",
    "chain",
    "chromium_triiodide",
    "cobalt",
    "coercive_field",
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
    "neodymium_iron_boron",
    "nickel",
    "palladium_iron_iridium",
    "permanent_magnet",
    "quantum_exchange",
    "quantum_temperatures",
    "rare_earth_magnet",
    "read_tb2j",
    "simulate",
    "square",
    "topological_charge",
    "triangular",
    "yttrium_iron_garnet",
]
