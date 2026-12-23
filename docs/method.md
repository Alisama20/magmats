# The method

## Energy

Each magnetic atom has a spin, a unit vector $`e_i`$. The energy is

```math
E = -\sum_{i<j} J_{ij} \left( e_i^x e_j^x + e_i^y e_j^y + a\, e_i^z e_j^z \right) - \sum_i K_i (e_i^z)^2 - \sum_i \mu_i B e_i^z .
```

The exchange $`J`$ aligns the neighbours, $`K`$ and $`a`$ make the axis z easy or hard, and $`\mu`$ is the moment of an atom in the field $`B`$. Each pair is counted once. Some papers count it twice, or use spins of length $`S`$. Then their constants need a factor, two or $`S^2`$. If the constants come from magnons, I use the square of the length of a quantum spin, $`S(S+1)`$, instead of $`S^2`$. This is only an approximation. In BiFeO₃ it makes the temperature 1.4 times higher. With `ising=True` the spins only point up or down.

## Order

At the critical temperature a pattern of spins appears. The program finds it with the theory of mean field. For a wave $`q`$, the exchange between the atoms $`a`$ and $`b`$ of the cell is a matrix,

```math
J_{ab}(q) = \sum_R J_{ab}(R)\, e^{2 \pi i q \cdot R} ,
```

where $`R`$ is the cell of the second atom. The pattern is the vector of its largest eigenvalue $`\lambda`$, and the temperature of mean field is $`\lambda / 3k`$ for vectors and $`\lambda / k`$ for Ising spins. In a ferromagnet the wave is zero and all the amplitudes are positive.

The program looks at the waves whose components are 0 and 1/2, where the pattern repeats in one or two cells. If another wave has a larger eigenvalue, such as in a spiral or in a layer of triangles with negative exchange, it says so and does not look for the temperature.

The order $`m`$ is the sum of the spins with the amplitudes of the pattern. Some crystals have several equivalent patterns, such as MnO with four. Then $`m^2`$ is the sum of all.

## Moves

The simulation gives each state its probability, $`\exp(-E / kT)`$. A step has these moves:

1. **Heat bath** [1]. Each spin gets a new direction from its exact distribution in the field $`h`$ of its neighbours. The component along the field is
```math
c = 1 + \frac{kT}{h} \ln\left( u + (1 - u)\, e^{-2h/kT} \right),
```
   where $`u`$ is a random number between zero and one. For Ising spins this is the rule of Glauber [2]. The rule of Metropolis [3] is also there.
2. **Turns** [4]. Each spin turns half a circle around its field. The exchange energy does not change, and the state changes a lot.
3. **Clusters** of Wolff [5]. A group of aligned spins reflects in a random plane. Near the Curie temperature the groups are large, and moves of one spin are slow. In a uniaxial crystal the planes are the ones that keep the energy of the anisotropy.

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

The constants of [7] and the ones of TB2J [11] count each pair twice, so they are multiplied by two here. The ones of [8] are for spins of length 3/2. A test checks both changes with other numbers of the papers: the temperature of mean field and the gap of the magnons.

## Tests

- Energy, moment and heat capacity of 16 Ising spins against the sum over all the states.
- Energy of a chain of vectors [9].
- The same for a chain with two kinds of atoms and opposite spins.
- Free spins with field and anisotropy against an integral.
- An antiferromagnet against a ferromagnet, because a rotation of half of the spins changes one into the other.
- All the moves against each other in a crystal with an easy axis.
- Critical temperatures of four models.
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
