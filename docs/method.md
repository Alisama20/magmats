# The method

## Energy

Each magnetic atom has a spin, a unit vector $`e_i`$. The energy is

```math
E = -\sum_{i \lt j} J_{ij} \left( e_i^x e_j^x + e_i^y e_j^y + a\, e_i^z e_j^z \right) - \sum_{i \lt j} D_{ij} \cdot (e_i \times e_j) - \sum_i K_i (e_i^z)^2 - \sum_i \mu_i B e_i^z .
```

The exchange $`J`$ aligns the neighbours, $`K`$ and $`a`$ make the axis z easy or hard, and $`\mu`$ is the moment of an atom in the field $`B`$. The vector $`D`$ of Dzyaloshinskii and Moriya [12, 13] makes an angle between two neighbours. At an interface it is in the layer and perpendicular to the bond, and in the bulk of some crystals it is along the bond. Each pair is counted once. Some papers count it twice, or use spins of length $`S`$. Then their constants need a factor, two or $`S^2`$. If the constants come from magnons, the critical temperature needs the square of the length of a quantum spin, $`S(S+1)`$, instead of $`S^2`$. El Mendili and Zhitomirsky [16] prove that this is the first term of a series in $`1/S(S+1)`$. In BiFeO₃ it makes the temperature 1.4 times higher. `curie_temperature(material, spin=S)` uses this length, and also the [next term](#critical-temperature-of-quantum-spins). With `ising=True` the spins only point up or down.

The anisotropy of an atom can have up to three constants, $`K_1 \sin^2 \theta + K_2 \sin^4 \theta + K_3 \sin^6 \theta`$, with the angle $`\theta`$ from the axis z. With only the first one it is the same as in the formula, except for a constant.

With `dipoles=True` there is also the magnetic force between all the moments,

```math
E_d = \frac{\mu_0}{4 \pi} \sum_{i \lt j} \frac{\mu_i \mu_j}{r_{ij}^3} \left[ e_i \cdot e_j - 3 (e_i \cdot \hat{r}_{ij}) (e_j \cdot \hat{r}_{ij}) \right] .
```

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

With an easy axis and dipoles, the matrix also has the component zz of the force between them. Without an easy axis only the exchange decides the pattern. The dipoles never decide if there is a spiral.

## Dipoles

The force between dipoles falls slowly, so each atom feels all the atoms of the block and all their copies. The program adds the copies only once, and saves a tensor for each pair of atoms.

- In a crystal it is the sum of Ewald [21]. One part falls fast with the distance, and the other one is a sum over waves. The wave zero is the field of the surface, and it is not there. So the block is inside a long needle, or in one domain of a sample with many of them. The field of a uniform magnet is then the one of Lorentz, $`\mu_0 M / 3`$.
- In a layer and in a chain it is a direct sum up to a large distance with a soft end, and an integral for the rest.

Then a step looks at all the pairs, and the time grows with the square of the number of atoms. A thousand atoms are fast, and ten thousand are slow. There are no clusters with dipoles, because the force has both signs.

An atom also feels its own copies. If the block is not a cube, this is a small anisotropy, and the program has it.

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

## Critical temperature of quantum spins

A quantum spin $`S`$ is a vector of length $`\sqrt{S(S+1)}`$ whose components do not commute. At high temperature this changes the probability of a state a bit. The expansion of Wigner [22] and Kirkwood [23] gives the first change. I write the quantum spins as functions on a sphere with the symbols of Stratonovich, where a spin is exactly $`\sqrt{S(S+1)}\, e_i`$. The probability of the classical state is then $`\exp(-\beta E + w)`$, with $`\beta = 1/kT`$ and

```math
w = \frac{1}{S(S+1)} \left[ \frac{\beta^2}{16} \left( \sum_i |\tau_i|^2 - 2 \sum_i d_i^2 - 2 \sum_{i \ne j} J_{ij}^2\, e_i \cdot e_j \right) + \frac{\beta^3}{24} \left( \sum_i d_i |\tau_i|^2 - \sum_{i \ne j} J_{ij}\, \tau_i \cdot \tau_j \right) \right] .
```

Here $`F_i = \sum_j J_{ij} e_j`$ is the field of the neighbours, $`d_i = e_i \cdot F_i`$ is the energy of a spin in it, and $`\tau_i = e_i \times F_i`$ is its torque. The rest of the change falls with the square of $`S(S+1)`$. With other forms of the exchange the squares $`J_{ij}^2`$ are the cofactors of the tensor of the bond. The energy of the anisotropy is $`K \sqrt{1 - 3/4S(S+1)}`$ times the classical one, and it has its own terms. If the spins are different, each one has its $`S`$.

The mean of $`w`$ is not important for the order. What moves the critical temperature is how $`w`$ changes with the order. The cumulant of Binder feels a small change $`w`$ as much as a change of $`\beta`$:

```math
T_c = \frac{T_{\mathrm{cl}}}{1 + \delta} , \qquad \delta = \frac{D[w]}{\beta\, D[E]} , \qquad D[x] = \frac{\langle m^4 x \rangle}{\langle m^4 \rangle} - 2 \frac{\langle m^2 x \rangle}{\langle m^2 \rangle} + \langle x \rangle .
```

$`T_{\mathrm{cl}}`$ is the critical temperature of classical spins of length $`\sqrt{S(S+1)}`$, and one more simulation of the large block at this temperature gives $`\delta`$.

El Mendili and Zhitomirsky [16] find the numbers of this term with a fit to series of high temperature, and they leave its calculation for later. Here it comes from the simulation, for any crystal and exchange. Garanin, Kladko and Fulde [24] have an effective energy for classical spins of length $`S`$, with coherent states. The dipoles are in the simulation, but not in $`w`$.

## Quantum spin waves

A classical spin can turn by any small angle, so at low temperature each wave of spins has the energy $`kT`$. In a real magnet a wave has a number of quanta of energy $`E(q)`$, and in a cold magnet there are few of them. This is why the magnetization of a cold simulation falls like $`T`$, and the measured one like $`T^{3/2}`$, the law of Bloch.

`magnons` gives $`E(q)`$ at zero temperature. Each spin has the length $`S`$, half of its moment in Bohr magnetons, and small quantum turns around its direction in the order of the material. With one atom in each cell of a ferromagnet

```math
E(q) = \frac{1}{S} \sum_j J_{0j} \left( 1 - \cos(q \cdot r_j) \right) + \frac{2K}{S} .
```

In the other orders the waves of all the atoms of the pattern mix, and the energies come from the transformation of Bogoliubov with the method of Colpa [17].

`quantum_temperatures` looks for the temperature where the quantum waves make the same disorder as the simulation. A simulation at the temperature $`T_c`$ has the order $`m`$. With disorder the waves are softer, and I use $`m E(q)`$ for their energies.

1. The mean of a classical spin with these waves is the function of Langevin, $`L(x) = \coth(x) - 1/x`$, with

```math
\frac{1}{x} = \frac{k T_c}{S} \left\langle \frac{1}{m E(q)} \right\rangle_q .
```

2. At the real temperature $`T`$ the number of quanta for each atom is

```math
\Phi(T) = \left\langle \frac{1}{e^{m E(q) / kT} - 1} \right\rangle_q ,
```

and the mean of a quantum spin with them is the formula of Callen [18]:

```math
C(\Phi) = \frac{(S - \Phi) (1 + \Phi)^{2S+1} + (S + 1 + \Phi) \Phi^{2S+1}}{S \left[ (1 + \Phi)^{2S+1} - \Phi^{2S+1} \right]} .
```

3. $`T`$ is the solution of $`C(\Phi(T)) = L(x)`$.

There are no parameters to fit, and the limits are correct:

- For a long spin both formulas are the same, and $`T = T_c`$.
- In a cold ferromagnet $`C = 1 - \Phi / S`$, which is the law of Bloch.
- Near the critical temperature $`T = T_c (S + 1) / S`$, which is the rule of [16].

With dipoles the sums of Ewald have the phase of each wave. A long wave of a ferromagnet has then the energy of Holstein and Primakoff [25], which depends on its direction.

`quantum_temperatures` does not have the change $`w`$ of the last section, so near the critical temperature it is a bit high.

An antiferromagnet has quanta at zero temperature too, and $`\Phi`$ includes them. Then the coldest simulations have more order than the real material at any temperature, and the result is a NaN. If there are several kinds of atoms, each one has its $`x`$ and its $`\Phi`$, and the means over all the atoms are equal.

The mean over $`q`$ is an integral with more points near zero, where the energies are small. In a simple cubic crystal it gives the integral of Watson, 1.5164, with an error of 0.01 %.

The method needs constants for spins of length $`S`$. In a metal the constants of first principles give a good critical temperature without the last factor, and there only $`T`$ divided by its value at the critical temperature has a meaning. The constants of yttrium iron garnet in this package are $`J S (S + 1)`$, with the $`J`$ of Cherepanov, Kolokolov and L'vov [19] and $`S = 5/2`$, so its critical temperature already has the factor. For its waves use `magnons(material, waves, spin=3.5)`, which gives the energies with $`J S`$.

## Permanent magnets

The anisotropy of a hot magnet is not the one of its atoms, because their spins do not point in the same direction. `permanent_magnet` uses the constrained Monte Carlo of Asselin and others [27]: the magnetization has a fixed direction, at an angle $`\theta`$ from the axis z, and the spins move under it. Two atoms move at the same time. The first one turns at random, and the second one cancels the change of the moment across the direction. I use moments of any size, as Toga and others [28] do. The move is accepted with the probability

```math
\min \left[ 1, \; \left( \frac{M'}{M} \right)^2 \left| \frac{e_{j \parallel}}{e'_{j \parallel}} \right| e^{-\Delta E / kT} \right] ,
```

where $`M`$ is the size of the moment, $`j`$ is the second atom, $`\parallel`$ is the component along the direction, and the prime is the value after the move.

The slope of the free energy is the mean of the change of the energy when all the spins turn together. A fit of eight angles gives the constants of the whole magnet:

```math
\frac{\partial F}{\partial \theta} = \left\langle \frac{\partial E}{\partial \theta} \right\rangle = \sin 2 \theta \left( K_1 + 2 K_2 \sin^2 \theta + 3 K_3 \sin^4 \theta \right) .
```

The energy of `Nd2Fe14B` also changes a little with the angle around the axis z, and this package does not have it.

From the constants and the magnetization $`M_s`$ in A/m come the saturation $`\mu_0 M_s`$, the anisotropy field $`2 K_1 / M_s`$, which is where a perfect magnet without its own field turns around at once, and the largest energy product, $`\mu_0 M_s^2 / 4`$. A real magnet has defects, and its coercive field is several times smaller.

### The temperature of a metal

In a metal and at room temperature a classical simulation has too much disorder, and the last section only corrects the temperature after the simulation. This is not good for `Nd2Fe14B`. The iron is far from its critical temperature and its waves are quantum. The neodymium feels a weak exchange, and it is hot already at 200 K.

`quantum_exchange` gives each temperature its own exchange between the atoms of the metal, and nothing else changes. With the waves of these atoms alone, the order $`m`$ of the quantum spins and of the classical ones comes from

```math
m = C \left( \Phi(T, m) \right) \qquad \text{and} \qquad m = L \left( x(T', m) \right) .
```

These two equations also have a critical temperature. It is not very good, but the order against $`T / T_c`$ is, and it only depends on the shape of the exchange. So I take the measured critical temperature for the quantum spins, and the one of `curie_temperature` for the classical ones. If the real temperature $`T`$ has the order of the simulation at $`T'`$, the exchange is multiplied by $`T / T'`$. A simulation at $`T`$ has then iron with the disorder of $`T'`$, and neodymium with its own heat.

Other simulations of this magnet correct the temperature with a power of $`T / T_c`$. Gong and others [30] fit one power to the measured magnetization, and Naden [31] writes that each kind of atom can have its own one. Here the correction comes from the spin waves, without a fit.

The scale of the exchange of the metal has no effect on the result. The one between the metal and the rare earth does. The rare earth is still a classical vector. One ion of neodymium with its ten quantum levels, in the same crystal field and the same exchange, gives 3.5 MJ/m³ at 293 K, and the classical one 0.8 MJ/m³. The next section has these levels.

### The quantum levels of a rare earth

In `Nd2Fe14B` each rare earth is surrounded by iron, and it almost does not feel the other rare earths. `rare_earth_magnet` uses the theory of Yamada and others [32]. The iron has a direction $`\mathbf{n}`$ and an order $`m(T)`$, and each ion has the energy

```math
H = \sum_{k = 2, 4, 6} \theta_k A_k \langle r^k \rangle O_k^0 - (1 - g) \, X \, m(T) \; \mathbf{n} \cdot \mathbf{J} .
```

$`O_k^0`$ are the operators of Stevens, and their factors $`\theta_k`$ and the factor $`g`$ come from the rules of Hund. $`X`$ is the field of the iron on the spin of the electrons, $`2 \mu_B H / k`$ in kelvin. The spin of the electrons is $`(g - 1) \mathbf{J}`$ and it is opposite to the iron, so the light rare earths, with $`g < 1`$, have their moment along the iron, and the heavy ones against it. That is why dysprosium makes the magnet weaker.

The energy is a matrix of $`2J + 1`$ rows, with an exact solution. The free energy of the magnet is

```math
F(\theta) = K_{Fe}(T) \sin^2 \theta - k T \sum_i \ln \mathrm{Tr} \, e^{-H_i(\theta) / k T} ,
```

and a mixture is only the sum over its ions. $`K_1`$ is the exact second derivative at the axis, and $`K_2`$ and $`K_3`$ are a fit of the other angles. For the anisotropy field I use the way of the measurements. A small field $`B`$ across the axis turns the iron, and also each ion, by a different angle. The moment across is $`\chi B`$, and the anisotropy field is the one where this line gets to the saturation, $`M_s / \chi`$. If all the moments turn together, this is $`2 K_1 / M_s`$. In `Dy2Fe14B` they do not, and that formula gives 27 T at room temperature instead of 16 T. The measured field is 15 T.

These are all the numbers that go in. Yamada and others found the crystal field and the field $`X`$ of dysprosium from measured magnetization curves of these compounds. I do not change any number to agree with the measurements of the README:

| | Value | Source |
|---|---|---|
| $`A_k \langle r^k \rangle`$ of neodymium | 295.3, −29.5 and −22.8 K | Yamada et al. [32], as Toga et al. [28] write them |
| $`\langle r^k \rangle`$ of each ion | | Freeman and Desclaux [33] |
| $`X`$ of Pr and Nd | 621 K | mean of the constants of [28] |
| $`X`$ of Gd | 435 K | measured with neutrons [34] |
| $`X`$ of the heavier ions | 290 K | the one of Dy in [32], as Miura and Sakuma [35] give it |
| $`K_{Fe}(T)`$ | from 0.8 to 1.1 MJ/m³ | measured in Y₂Fe₁₄B, with the formula in [35] |
| $`m(T)`$ | $`(1 - 0.6 t^{3/2} - 0.4 t^{5/2})^{1/3}`$, $`t = T / T_c`$ | shape of Kuz'min [36] for these compounds [37] |
| $`T_c`$ of each compound | 424 to 661 K | measured, in the table of Naden [31] |
| Moment of the iron | 31.3 Bohr magnetons for each formula | calculation of [28] |

The field $`X`$ is about twice as large for the light rare earths as for the heavy ones, and this is a known fact of these compounds [38]. The critical temperature of a mixture is the mean of the ones of its compounds. The energy of cerium is only the one of the iron, because in this compound it has lost its $`4f`$ electron.

### The coercive field of a grain

A grain has too many atoms, so `coercive_field` uses a continuous direction $`\mathbf{m}`$ in cells of about 1 nm. The energy has the exchange, the anisotropy, the field $`\mathbf{B}_d`$ of the grain on itself and the applied field:

```math
E = \int \Big[ A (\nabla \mathbf{m})^2 + K_1 s^2 + K_2 s^4 + K_3 s^6 - \frac{J_s}{\mu_0} \, \mathbf{m} \cdot \Big( \frac{\mathbf{B}_d}{2} + \mathbf{B} \Big) \Big] dV , \qquad s = \sin \theta .
```

The grain is a cube. Its own field is largest at the corners, and there the reversal starts, in a nucleus of some nanometres. Only a box of $`16 \sqrt{A / K_1}`$, plus the layers, has cells. The field between the cells comes from the formulas of Newell and others [39] with a Fourier transform. The rest of the grain is uniform, and its field is the one of the whole cube minus the one of the box, both with a formula. The last cells of the box do not turn, because a nucleus at the cut would cost only a half. The constants of a cell with two layers are the mean over its volume, so a skin can be thinner than a cell. With cells of $`0.55`$ instead of $`0.75 \sqrt{A / K_1}`$, or with a box 40 % larger, the coercive field of Nd₂Fe₁₄B changes less than 1 %.

This is only good for a hard magnet. The field of the grain across its axis changes with the logarithm of the distance to the corner, so in a softer magnet the spins lean far from the box too. With a box 50 % larger the result changes up to 2 % if the anisotropy field is three times the saturation, and up to 4 % if it is 2.2 times, but more than 10 % if it is 1.6 times. Below twice the saturation the result of a large grain is a NaN. In a small grain all the cells can turn, and there is no limit.

Without heat, I raise the field and find the least energy each time, until the corner turns. The steps are the ones of Barzilai and Borwein [40], and I first solve the exchange and the anisotropy of a uniform crystal for the slope, with a cosine transform. That makes the number of steps two to four times smaller.

With heat, the nucleus can jump. It tries $`f_0 = 10^{11}`$ times in a second, so the grain turns in a time $`t`$ if the barrier is

```math
\Delta E(B) = k T \ln (f_0 \, t) ,
```

which is $`25 \, k T`$ for one second [41]. The top of the barrier is a state where the energy has no slope, but it is not a minimum. The usual method moves a chain of many copies of the grain. Here a spring holds the moment $`M`$ of the corner along the field:

```math
E_s = E + \frac{c}{2} (M - M_0)^2 .
```

With a stiff spring the least energy is a stable state for each $`M_0`$. I move $`M_0`$ from the start until the spring does not push. There the slope of $`E`$ alone is zero, so it is the top of the barrier, and one state is enough. If the state jumps over the top, the spring was too soft, and the program makes it stiffer. The change of the barrier with the field comes for free: it is the change of the moment, $`d \Delta E / d B = -\Delta M`$. The activation volume is $`\mu_0 \Delta M / J_s`$. Then I look for the field where the barrier has the right height.

The grains around make a field too. The charges at the bottom of a grain that has turned around push the corner of the one below. A corner sees a quarter of a large plane, so each of these grains makes $`J_s / 8`$, and the four that can touch it make $`J_s / 2`$. If the grains touch, the reversal goes from one to the next, so the corner has all of them: that is `neighbors=0.5`. If a layer that is not magnetic keeps them apart, each grain turns on its own. At the coercive field half of them have turned, and the mean of their fields is zero: that is `neighbors=0`. This field only moves the result.

For the ions that do not turn with the iron, $`K_1`$ here is the one that gives the measured anisotropy field. The stiffness of `rare_earth_magnet` is 7.7 pJ/m for Nd₂Fe₁₄B at 300 K [41], and it changes with the square of the moment of the iron. At 450 K this gives 5.2 pJ/m, and [42] uses 4.9.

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
| Nd₂Fe₁₄B | pairs up to 3.52 Å, from first principles, and the crystal field of neodymium | Toga et al. [28] |

The constants of [7], [15] and [28] and the ones of TB2J [11] count each pair twice, so they are multiplied by two here. The ones of [8] are for spins of length 3/2. I read the ones of [28] from a figure, and the temperature of mean field is the one of the paper, 1171 K. A test checks both changes with other numbers of the papers: the temperature of mean field and the gap of the magnons.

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
- Spin waves of a ferromagnet, an antiferromagnet, spins at 120 degrees and a spiral with $`D`$ against exact formulas, and the stiffness of the garnet against the one of [20].
- The part of the spin that four antiferromagnets lose at zero temperature.
- The three limits of the real temperature.
- The slope of the energy and the moment of two different atoms with a fixed direction, against an integral.
- The three constants of a cold magnet, and the law of Callen and Callen [29] when it is warm.
- The order with `quantum_exchange` against `quantum_temperatures`.
- The factors of Stevens and $`g`$ of each rare earth against the rules of Hund, with exact fractions.
- The anisotropy field against the least energy of the whole magnet in a field, and the three constants against the energy of each angle.
- A cold ion with a strong exchange against the formula of a state with all its spin along the iron.
- The coercive field of a uniform grain against the formula of Stoner and Wohlfarth, and the one of a flat layer without anisotropy against its exact equation, $`k \tan(k t) = q`$ [43].
- The field of a uniform cube from the cells against its formula, and the field of the corner against the one in the whole cube.
- The slope of the energy of a grain with layers against differences, and the slope of the barrier against the moment.
- The coercive field with a whole grain against the one with only its corner.
- The coercive field of a cold crystal that turns as a whole against its formula, and the one of a small soft grain with a hard shell against the mean of the constants.
- The barrier with a spring that is too soft or too stiff against the usual one.
- The quantum change $`w`$ against the exact levels of two spins of length 8, with anisotropy and with $`D`$.
- Critical temperatures of two models with spins of 1 against series.
- The sums of the force between dipoles against known patterns [26], against a larger cell and in the three dimensions.
- The energy of a block with dipoles against the sum of all the pairs.
- Sixteen Ising spins with dipoles against the sum over all the states, and two vectors against an integral.
- The long waves of a ferromagnet with dipoles against [25].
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
16. A. El Mendili and M. E. Zhitomirsky, [arXiv:2602.16501](https://arxiv.org/abs/2602.16501) (2026).
17. J. H. P. Colpa, *Physica A* **93**, 327 (1978).
18. H. B. Callen, *Physical Review* **130**, 890 (1963).
19. V. Cherepanov, I. Kolokolov and V. L'vov, *Physics Reports* **229**, 81 (1993).
20. C. M. Srivastava and R. Aiyar, *Journal of Physics C* **20**, 1119 (1987).
21. P. P. Ewald, *Annalen der Physik* **369**, 253 (1921).
22. E. Wigner, *Physical Review* **40**, 749 (1932).
23. J. G. Kirkwood, *Physical Review* **44**, 31 (1933).
24. D. A. Garanin, K. Kladko and P. Fulde, *European Physical Journal B* **14**, 293 (2000).
25. T. Holstein and H. Primakoff, *Physical Review* **58**, 1098 (1940).
26. J. M. Luttinger and L. Tisza, *Physical Review* **70**, 954 (1946).
27. P. Asselin et al., *Physical Review B* **82**, 054415 (2010).
28. Y. Toga, M. Matsumoto, S. Miyashita, H. Akai, S. Doi, T. Miyake and A. Sakuma, *Physical Review B* **94**, 174433 (2016).
29. H. B. Callen and E. Callen, *Journal of Physics and Chemistry of Solids* **27**, 1271 (1966).
30. Q. Gong, M. Yi, R. F. L. Evans, B.-X. Xu and O. Gutfleisch, *Physical Review B* **99**, 214409 (2019).
31. A. J. Naden, [doctoral thesis](https://etheses.whiterose.ac.uk/id/eprint/37043/), University of York (2023).
32. M. Yamada, H. Kato, H. Yamamoto and Y. Nakagawa, *Physical Review B* **38**, 620 (1988).
33. A. J. Freeman and J. P. Desclaux, *Journal of Magnetism and Magnetic Materials* **12**, 11 (1979).
34. M. Loewenhaupt, I. Sosnowska, A. Taylor and R. Osborn, *Journal of Applied Physics* **69**, 5593 (1991).
35. D. Miura and A. Sakuma, [arXiv:1812.03611](https://arxiv.org/abs/1812.03611) (2018).
36. M. D. Kuz'min, *Physical Review Letters* **94**, 107204 (2005).
37. J. Boust et al., [arXiv:2206.15093](https://arxiv.org/abs/2206.15093) (2022).
38. E. Belorizky, M. A. Fremy, J. P. Gavigan, D. Givord and H. S. Li, *Journal of Applied Physics* **61**, 3971 (1987).
39. A. J. Newell, W. Williams and D. J. Dunlop, *Journal of Geophysical Research* **98**, 9551 (1993).
40. J. Barzilai and J. M. Borwein, *IMA Journal of Numerical Analysis* **8**, 141 (1988).
41. J. Fischbacher et al., *Applied Physics Letters* **111**, 072404 (2017), [arXiv:1708.01880](https://arxiv.org/abs/1708.01880).
42. S. Bance, J. Fischbacher and T. Schrefl, *Journal of Applied Physics* **117**, 17A733 (2015), [arXiv:1603.08365](https://arxiv.org/abs/1603.08365).
43. A. Aharoni, *Physical Review* **119**, 127 (1960).
