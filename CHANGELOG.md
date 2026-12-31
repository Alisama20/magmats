# Changelog

The format is the one of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.7.0] - 2026-12-31

### Added

- `coercive_field` gives the opposite field that a real magnet resists against the temperature, with the size of its grains, a damaged skin, a shell of another magnet, the grains around and the heat ([#21](https://github.com/Alisama20/magmats/issues/21)).
- `HardMagnet` holds measured constants of a magnet for it, and `rare_earth_magnet` now also gives the exchange stiffness.
- A benchmark of the coercive field against another calculation and against measured magnets of several grain sizes and temperatures, and an example.

## [0.6.0] - 2026-12-30

### Added

- `rare_earth_magnet` gives the saturation, the anisotropy, the anisotropy field and the largest energy product of R₂Fe₁₄B against the temperature, where R is one rare earth or a mixture, such as `{"Nd": 0.9, "Dy": 0.1}`. Each ion has its quantum levels ([#19](https://github.com/Alisama20/magmats/issues/19)).
- A benchmark of these magnets against measurements, and an example with the dysprosium of the magnet of a motor.

### Changed

- The documentation says that the constants of the iron in `neodymium_iron_boron` are too large, and that the anisotropy of this material in `permanent_magnet` is right partly because two errors cancel.

## [0.5.0] - 2026-12-30

### Added

- `permanent_magnet` gives the anisotropy, the saturation, the anisotropy field and the largest energy product of a magnet at each temperature, with constrained Monte Carlo ([#16](https://github.com/Alisama20/magmats/issues/16)).
- `neodymium_iron_boron`, the material of the strongest permanent magnets.
- The anisotropy of an atom can have three constants: `anisotropy=(K1, K2, K3)`.
- `quantum_exchange` changes the exchange of a metal at each temperature, so a simulation has the order of the quantum spin waves. `permanent_magnet(..., curie=585, metal=["Fe"])` uses it, and then its temperatures are the real ones.
- A benchmark of permanent magnets against an exact law, another simulation and measurements.

### Fixed

- With exchange constants by kinds and distance, a pair of atoms had two constants if two distances of the same kinds differ less than 2 %. Now it takes the closest one ([#17](https://github.com/Alisama20/magmats/issues/17)).
- `quantum_temperatures` and `magnons` were very slow on Windows for crystals with many atoms in the cell. With 56 atoms they now take seconds instead of minutes.

### Changed

- The order of a crystal where all the exchange is positive comes at once, without the search for spirals.

- The benchmark of quantum critical temperatures also has the crystal of diamond, where the difference is 3.2 % for equal spins of 1/2. The README said that it was always within 1.3 %.

## [0.4.0] - 2026-12-29

### Added

- `curie_temperature(material, spin=S)` gives the critical temperature of quantum spins, with S(S + 1) and with the first quantum change of the probability of each state ([#11](https://github.com/Alisama20/magmats/issues/11)). `Curie.classical` is the temperature without this change.
- The force between dipoles, with `Material(..., dipoles=True)`. It is in `simulate`, `curie_temperature`, `ground_state`, `magnons` and `quantum_temperatures` ([#12](https://github.com/Alisama20/magmats/issues/12)).
- A benchmark of the critical temperature of quantum spins against series, and one of dipoles against LiHoF₄, thin films, EuO and EuS.

### Fixed

- The README did not explain why the critical temperature of Ba₃NbFe₃Si₂O₁₄ is not the one of another simulation.

## [0.3.0] - 2026-12-29

### Added

- Spirals: `Material.order` finds them, `simulate` and `curie_temperature` work with them, and `Material.block` gives a block where they fit ([#6](https://github.com/Alisama20/magmats/issues/6)).
- Dzyaloshinskii-Moriya exchange, with `dmi` in a `Material` or in each `Bond`, and `read_tb2j(..., dmi=True)`.
- `ground_state` finds the spins with the least energy in a field, and `topological_charge` counts the skyrmions.
- `palladium_iron_iridium`, a layer of iron with skyrmions.
- A benchmark of spirals and skyrmions against papers.
- `quantum_temperatures` finds the real temperature where the order is the one of a classical simulation, with quantum spin waves and without parameters ([#8](https://github.com/Alisama20/magmats/issues/8)).
- `magnons` gives the energies of the spin waves of any order.
- A benchmark of the magnetization of EuO, EuS and four metals, and of the critical temperature of five insulators, against measurements.

### Changed

- `Material.table` also gives the vectors, so it has four results.
- The name of a pattern that does not repeat in one or two cells is `"spiral"`. It was `"other"`, which is now only for Ising spins and for many patterns with the same energy.

## [0.2.0] - 2026-12-23

### Added

- Antiferromagnets and ferrimagnets. Each atom of the cell can have its own moment, exchange and anisotropy, and `Material.order` finds how the spins point.
- `read_tb2j` reads the exchange that TB2J calculates from first principles.
- `film` cuts a film of a material.
- `Simulation.order` and `Simulation.sublattices`.
- Yttrium iron garnet, and the crystal `garnet`.
- Exchange by kinds of atoms, or with a list of `Bond`.
- A notebook that also works in the browser.

### Changed

- `Material.bonds` is now a tuple with each pair of atoms. In 0.1.0 it was a method with the shells.
- `Simulation.steps` has more columns, and its moment is in Bohr magnetons.
- A layer of vectors without an easy axis gives an error in `curie_temperature`, because it has no Curie temperature.

### Fixed

- A block so small that an atom was its own neighbour gave wrong results. Now it gives an error.

## [0.1.0] - 2026-12-23

First version as a package. The tag `coursework` has the notebooks of the Ising model that it began with.

### Added

- `simulate`: Monte Carlo simulation of Ising and vector spins in any crystal or layer, with field, anisotropy, three kinds of moves and errors.
- `curie_temperature` and `calibrate`.
- `cooling`: change of entropy, rise of the temperature and refrigerant capacity.
- Iron, cobalt, nickel, gadolinium and a layer of CrI₃.

### Changed

- The license is MIT. It was GPL-2.0.

### Fixed

- The English notebook had an error of syntax in the cell of the animation, so it did not run to the end.

[0.5.0]: https://github.com/Alisama20/magmats/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/Alisama20/magmats/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Alisama20/magmats/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/Alisama20/magmats/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/Alisama20/magmats/releases/tag/v0.1.0
