# Annual income and sign restrictions by income band

Second of three exercises on the model of the repository at commit 33a4886. In the folder `controesempio` an alternative model reverses the ranking of the consumption responses of the two wealth groups, while reproducing aggregate consumption, the average income of the groups and 16 probabilities of a rise and of a fall of income. This folder asks which observations on annual income, such as those collected by household surveys, make a similar reversal more costly. The folder contains no microdata. The file `calcoli/outputs/ECV_estratto.json` reports only aggregate coefficients and covariance matrices of the estimates on the Spanish survey, described in the folder `spec3`.

## Experiment

The base year consists of the four quarters before the monetary policy shock, the following year of quarters 0 to 3. Households are assigned to two wealth groups according to the bonds chosen in the second quarter of the base year. Group 1 contains those with bonds worth less than one month of average income, group 2 the others. Every household remains in its group. Households are also divided into two bands according to the income of the base year, the bottom third of the distribution (L) and the upper two thirds (U), with the same cut-off for the two groups and with proportional allocation of the households whose income coincides with the cut-off.

A household experiences a fall when the ratio of its income to aggregate income decreases by at least 8 percent between the two years. The risk differential of a band is the difference, within the band, between the probability of a fall in group 1 and in group 2.

An alternative model differs from the reference only in the transition probabilities of the earnings state after the shock, which may depend on the group, and must reproduce the aggregate consumption of the reference in every quarter. Its distance from the reference is the relative entropy $`\mathcal{D}(\tilde p\,\|\,p)`$ defined in the main README. An equalisation is an alternative model in which the consumption responses of the two groups in the first year coincide. The sign restriction in a band requires that the risk differential of that band not exceed that of the reference after the same shock.

## Specifications of the transitions

With `two` the transition probabilities are those of the main README. For $`e' \neq e`$,

```math
\tilde p_t(e' \mid e, j) = p(e' \mid e)\,\bigl(1+\Delta^{\mathrm{risk}}_{j,t}\bigr) \times
\begin{cases} 1+\Delta^{\mathrm{mean}}_{j,t} & \text{if } e' > e, \\ 1-\Delta^{\mathrm{mean}}_{j,t} & \text{if } e' < e, \end{cases}
```

and the probability of remaining in $`e`$ is such that the probabilities sum to one. The two terms are common to all initial states. In the code the parameters are the two factors that multiply the probabilities of upward and of downward moves.

With `bd` the transition matrix of the reference is read as that of a continuous-time chain with moves between adjacent states, observed after one quarter. Each of the 12 transition rates may vary by group and by quarter and is constant within the quarter, and the quarterly probabilities are the exponential of the matrix of rates.

The two specifications are not nested.

## Results

The first two columns of figures report the share of the initial difference between the consumption responses of the two groups that remains when the alternative model satisfies the sign restriction and its distance does not exceed that of the equalisation without restriction. The last column is the ratio between the distance of an equalisation with the restriction in U and that of an equalisation with the restriction in L.

| Specification | Parameterisation | Remaining share, restriction in L | Remaining share, restriction in U | Distance with the restriction in U over distance with the restriction in L |
|---|---|---:|---:|---:|
| `bd` | `liquid` | 0.05% | 22.52% | 1.6613 |
| `bd` | `total` | 1.07% | 14.97% | 1.3520 |
| `two` | `liquid` | 42.67% | 26.25% | 0.6053 |
| `two` | `total` | 27.68% | 18.51% | 0.7925 |

The initial difference is 0.1404 percentage points in `liquid` and 0.4549 in `total`. The distance of the equalisation without restriction varies with the specification and with the parameterisation, and the two bands are to be compared within each row. The figures are solutions of the nonlinear problem on 120 points for bonds and 40 quarters. On the grid of 480 points and 64 quarters the comparison is made on the linearised problem, which gives 0.04% and 21.68% for `bd` and 41.91% and 25.31% for `two` in `liquid`, 1.09% and 15.22% for `bd` and 27.71% and 18.31% for `two` in `total`.

## Linearised problem

For small deviations the distance is quadratic and the constraints are linear. Let $`\mathcal{D}^{*}`$ be the distance of the equalisation without sign restriction, `m` the change of the risk differential of a band in that equalisation, and `s` the largest reduction of the same differential that can be obtained, at distance $`\mathcal{D}^{*}`$, with deviations that leave unchanged the difference between the responses of the two groups and aggregate consumption. The distance of an equalisation that satisfies the restriction is

```math
\mathcal{D}^{*}\Bigl[1+\Bigl(\frac{\max\{m,0\}}{s}\Bigr)^{2}\Bigr],
```

the remaining share at distance $`\mathcal{D}^{*}`$ is $`1-[1+(m/s)^{2}]^{-1/2}`$ when `m` is positive, and an alternative model that eliminates 90 percent of the difference must raise the differential by at least $`0.9\,m-\sqrt{0.19}\,s`$. The units of `m` and `s` are percentage points of probability for an increase of 1 percent of aggregate after-tax income.

In `liquid` the ratio `m/s` of band L moves from 0.029 with `bd` to 1.401 with `two`, that of band U from 0.796 to 0.891. For band L, `m` = 0.030 and `s` = 1.031 become `m` = 0.308 and `s` = 0.220. With two terms common to all initial states the equalisation also moves the differential of band L, and little margin remains to offset the change.

## Reproduction

The first command uses the standard library of Python and the JSON files of the folder.

```bash
python calcoli/tabella.py
```

To rebuild the results from the model, NumPy, SciPy and the modules `model.py` and `closure.py` of the repository at commit 33a4886 are needed, and `check_sign.py` checks the Git hashes of the two modules. The variable `REPO` is the local copy of the repository. The replication writes to a new folder.

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export REPO=/path/to/the/repository
mkdir -p replica
cp calcoli/outputs/ECV_estratto.json replica/
for cal in liquid total
do
  for law in bd two
  do
    python calcoli/check_sign.py "$cal" "$law" --repo "$REPO" --out replica
    python calcoli/check_sign.py "$cal" "$law" --repo "$REPO" --out replica --local --fine
  done
  python calcoli/check_sign.py "$cal" two --repo "$REPO" --out replica --dynamic
done
python calcoli/tabella.py --out replica
```

The calculations were run with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 and repeated with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1. The JSON files store the numerical results, and the complete runs also produce the vectors of the deviations in NPZ format.

## Names used in the result files

The keys of the JSON files and the messages of `check_sign.py` are in Italian.

| In the files | In this document |
|---|---|
| `primo terzile`, `altri due terzili` | band L, band U |
| `ciascuna fascia`, `quote comuni` | restriction in each band, restriction on the average of the two bands with common weights |
| `pareggio_libero` | equalisation without sign restriction |
| `soluzione`, `soluzione_a_divario_chiuso` | solution at distance $`\mathcal{D}^{*}`$, equalisation with the restriction |
| `divario`, `divario_riferimento` | difference between the responses of the two groups, the same in the reference |
| `residuo_non_lineare`, `residuo_locale` | remaining share in the nonlinear and in the linearised problem |
| `costo_in_piu_non_lineare`, `costo_in_piu_locale` | additional distance of the equalisation with the restriction, relative to $`\mathcal{D}^{*}`$ |
| `carichi` | changes of the probability of a fall in the four cells (group 1 and L, 1 and U, 2 and L, 2 and U), in the units of `m`. In `ECV_estratto.json`, the estimated loadings |
| `soglia_90` | smallest change of the differential of band U when 90 percent of the difference is eliminated |
| `moltiplicatori` | multipliers of the sign restrictions |
| `massa_che_attraversa_la_soglia_punti` | households whose classification changes, in percent of the population |
| `equilibrio_prodotto_pp`, `consumo_aggregato_pp` | discrepancies in output and in aggregate consumption, in percentage points |

## Numerical checks and limits

- The solutions of the nonlinear problem satisfy the first-order conditions with active sign restrictions and positive multipliers. For each of them the equilibrium is solved again, and the largest discrepancy in output relative to the reference is below 10⁻⁹ percentage points.
- The income histories that count as a fall are determined at the reference. When they are determined again at the solutions, the households whose classification changes are at most 3.32 × 10⁻⁶ percent with `bd` and 1.5 × 10⁻⁵ percent with `two`. With the option `--dynamic` the classification is updated at every iteration, and the four remaining shares of `two` change by less than 0.001 points.
- In `liquid` the cell with liquidity and low income contains 1.85 percent of households on the grid of 120 points. With `bd`, when the sign restriction is imposed on the average of the differentials of the two bands with weights common to the two groups, the probability of a fall in that cell changes, in the units of `m`, by +0.338 at fixed distance and by +0.391 at the equalisation.
- Global optimality of the solutions and uniqueness of the equilibrium are not proved.
- The sign restrictions were formulated after the examination of the estimates on the Spanish survey.

## Sources

Simulations of the model of the repository. For `ECV_estratto.json`: Instituto Nacional de Estadística, Encuesta de Condiciones de Vida, own elaboration with data from the website of the INE, www.ine.es.
