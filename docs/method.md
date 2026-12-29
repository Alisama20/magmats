# The method

## Energy

Each magnetic atom has a spin, a unit vector $`e_i`$. The energy is

```math
E = -\sum_{i \lt j} J_{ij} \left( e_i^x e_j^x + e_i^y e_j^y + a\, e_i^z e_j^z \right) - \sum_{i \lt j} D_{ij} \cdot (e_i \times e_j) - \sum_i K_i (e_i^z)^2 - \sum_i \mu_i B e_i^z .
```

The exchange $`J`$ aligns the neighbours, $`K`$ and $`a`$ make the axis z easy or hard, and $`\mu`$ is the moment of an atom in the field $`B`$. The vector $`D`$ of Dzyaloshinskii and Moriya [12, 13] makes an angle between two neighbours. At an interface it is in the layer and perpendicular to the bond, and in the bulk of some crystals it is along the bond. Each pair is counted once. Some papers count it twice, or use spins of length $`S`$. Then their constants need a factor, two or $`S^2`$. If the constants come from magnons, I use the square of the length of a quantum spin, $`S(S+1)`$, instead of $`S^2`$. This is only an approximation. In BiFeO₃ it makes the temperature 1.4 times higher. With `ising=True` the spins only point up or down.

## Order

At the critical temperature a pattern of spins appears. The program finds it with the theory of mean field. For a wave $`q`$, the exchange between the atoms $`a`$ and $`b`$ of the cell is a matrix,

```math
J_{ab}(q) = \sum_R J_{ab}(R)\, e^{2 \pi i q \cdot R} ,
```

where $`R`$ is the cell of the second atom. The pattern is the vector of its largest eigenvalue $`\lambda`$, and the temperature of mean field is $`\lambda / 3k`$ for vectors and $`\lambda / k`$ for Ising spins. In a ferromagnet the wave is zero and all the amplitudes are positive.

The program looks first at the waves whose components are 0 and 1/2, where the pattern repeats in one or two cells. Then it goes uphill from the best points of a grid, and from points close to the first wave, because a weak $`D`$ makes long spirals. If one of them has a larger eigenvalue, the order is a spiral. With $`D`$, the matrix has the three components of each spin.

A spiral has spins far from the easy directions, and this costs energy. It is the order only if

```math
\frac{\lambda_{\mathrm{spiral}} - \lambda_{\mathrm{simple}}}{2} > \frac{8}{\pi^2} \left\langle K \left( 1 - \langle e_z^2 \rangle \right) \right\rangle
```

for an easy axis. The factor $`8 / \pi^2`$ is because the spins turn faster in the hard directions. For a long spiral in a layer this is the exact condition, $`D > 4 \sqrt{A K} / \pi`$, where $`A`$ is the stiffness of the exchange.

The order $`m`$ is the sum of the spins with the amplitudes of the pattern. Some crystals have several equivalent patterns, such as MnO with four. Then $`m^2`$ is the sum of all. In a spiral the amplitudes are complex. There are two sums for each wave, with a cosine and a sine, and $`m`$ is one for a perfect spiral. A block changes the wave a bit, to have a whole number of turns.

## Textures

`ground_state` cools several copies with heat bath from the temperature of mean field to a thousandth of it. Then each spin turns to its field, and 80 % more, until no spin moves. A part of the anisotropy is in the field, so that a step never raises the energy. One more copy begins with the order of the material.

The topological charge counts how many times the spins cover the sphere,

```math
Q = \frac{1}{4 \pi} \int e \cdot \left( \frac{\partial e}{\partial x} \times \frac{\partial e}{\partial y} \right) dx\, dy .
```

In a lattice it is the sum of the solid angles of the spins of each triangle of neighbours [14], and it is always a whole number.

## Moves

The simulation gives each state its probability, $`\exp(-E / kT)`$. A step has these moves:

1. **Heat bath** [1]. Each spin gets a new direction from its exact distribution in the field $`h`$ of its neighbours. The component along the field is
```math
c = 1 + \frac{kT}{h} \ln\left( u + (1 - u)\, e^{-2h/kT} \right),
```
   where $`u`$ is a random number between zero and one. For Ising spins this is the rule of Glauber [2]. The rule of Metropolis [3] is also there.
2. **Turns** [4]. Each spin turns half a circle around its field. The exchange energy does not change, and the state changes a lot.
3. **Clusters** of Wolff [5]. A group of aligned spins reflects in a random plane. Near the Curie temperature the groups are large, and moves of one spin are slow. In a uniaxial crystal the planes are the ones that keep the energy of the anisotropy. A reflection changes the sign of the energy of $`D`$, so with it there are no clusters.

The anisotropy is not in the first two moves. They accept or refuse the new direction with the rule of Metropolis for this part of the energy.

The number of clusters in a step is constant after the first half of the warming. To stop when a number of spins has turned would favour large clusters, and the result would be wrong.

## Curie temperature

The cumulant of Binder [6] is

```math
U = 1 - \frac{\langle m^4 \rangle}{3 \langle m^2 \rangle^2} .
```

With order it is 2/3. Without order it goes to $`1 - (n + 2) / 3n`$ for $`n`$ components, which is 0 for one and 4/9 for three. At the Curie temperature it is almost the same for all sizes, so the curves of two blocks cross there. The program

1. scans the small block from 1.1 to 0.1 times the temperature of mean field,
2. finds the crossing with a block twice as wide in a window of 15 %, which moves if the crossing is not inside,
3. repeats it in a window of 3 %, and fits a parabola to the difference.

The error comes from 200 fits with random changes of the size of the errors. It does not have the shift of the crossing in small blocks, which is 0.2 % to 0.4 %.

## Magnetic cooling

The entropy falls when a field aligns the spins. The relation of Maxwell gives the change,

```math
\Delta S = \int_0^B \left( \frac{\partial M}{\partial T} \right)_{B'} dB' , \qquad \frac{\partial M}{\partial T} = \frac{\langle E M \rangle - \langle E \rangle \langle M \rangle}{k T^2} ,
```

and the second formula avoids a numerical derivative. The first law gives the same without fluctuations,

```math
T \Delta S = E(B) - E(0) + \int_0^B M\, dB' .
```

The program uses both and takes the mean with weights. The integral has six points of Gauss, with more of them in small fields.

A small block has some order without a field, so its change of entropy is too small. In gadolinium at 2 T I get 3 J/(kg K) with 400 atoms, 4.1 with 3500 and 4.7 with 16000. The default is 8000.

If the material keeps its heat, its temperature rises until

```math
-\Delta S(T) = \int_T^{T + \Delta T} \frac{C(T')}{T'}\, dT' ,
```

where $`C`$ is the heat capacity of the spins in the field and the one of the lattice, from the theory of Debye.

The refrigerant capacity is the integral of $`-\Delta S`$ between the two temperatures where it is half of its maximum.

## Errors

Each copy is divided into 8 blocks of steps. The error of a quantity comes from the results without each of the blocks. The blocks have to be longer than the memory of the simulation, so use more steps near the Curie temperature.

## Materials

| Material | Exchange | Source |
|---|---|---|
| Iron, cobalt, nickel | ten shells, from first principles | Pajda et al. [7] |
| Gadolinium | nearest neighbours, for a Curie temperature of 293 K | this package |
| CrI₃ | nearest neighbours, from first principles | Torelli and Olsen [8] |
| Yttrium iron garnet | three shells, from magnons | Barker and Bauer [10] |
| Layer of iron between palladium and iridium | nine shells and $`D`$, from first principles | Böttcher et al. [15] |

The constants of [7] and [15] and the ones of TB2J [11] count each pair twice, so they are multiplied by two here. The ones of [8] are for spins of length 3/2. A test checks both changes with other numbers of the papers: the temperature of mean field and the gap of the magnons.

## Tests

- Energy, moment and heat capacity of 16 Ising spins against the sum over all the states.
- Energy of a chain of vectors [9].
- The same for a chain with two kinds of atoms and opposite spins.
- Free spins with field and anisotropy against an integral.
- An antiferromagnet against a ferromagnet, because a rotation of half of the spins changes one into the other.
- All the moves against each other in a crystal with an easy axis.
- Critical temperatures of five models, one of them with spins at 120 degrees.
- The pitch of a chain with two exchanges and of a chain with $`D`$.
- Energy of a warm chain with $`D`$ against the matrix of transfer.
- The anisotropy that ends a long spiral, against the energy of two walls.
- Topological charge of a skyrmion and of the opposite one in three lattices.
- Cooling of free spins against the function of Langevin.
- The error against the spread of 60 simulations.
- The compiled code against the same code in Python.

## References

1. Y. Miyatake, M. Yamamoto, J. J. Kim, M. Toyonaga and O. Nagai, *Journal of Physics C* **19**, 2539 (1986).
2. R. J. Glauber, *Journal of Mathematical Physics* **4**, 294 (1963).
3. N. Metropolis et al., *Journal of Chemical Physics* **21**, 1087 (1953).
4. M. Creutz, *Physical Review D* **36**, 515 (1987).
5. U. Wolff, *Physical Review Letters* **62**, 361 (1989).
6. K. Binder, *Zeitschrift für Physik B* **43**, 119 (1981).
7. M. Pajda, J. Kudrnovský, I. Turek, V. Drchal and P. Bruno, *Physical Review B* **64**, 174402 (2001).
8. D. Torelli and T. Olsen, *2D Materials* **6**, 015028 (2018).
9. M. E. Fisher, *American Journal of Physics* **32**, 343 (1964).
10. J. Barker and G. E. W. Bauer, *Physical Review Letters* **117**, 217201 (2016).
11. X. He, N. Helbig, M. J. Verstraete and E. Bousquet, *Computer Physics Communications* **264**, 107938 (2021).
12. I. Dzyaloshinsky, *Journal of Physics and Chemistry of Solids* **4**, 241 (1958).
13. T. Moriya, *Physical Review* **120**, 91 (1960).
14. B. Berg and M. Lüscher, *Nuclear Physics B* **190**, 412 (1981).
15. M. Böttcher, S. Heinze, S. Egorov, J. Sinova and B. Dupé, *New Journal of Physics* **20**, 103014 (2018).
