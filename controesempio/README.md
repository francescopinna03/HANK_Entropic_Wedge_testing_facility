# Two economies with the same aggregates and opposite rankings

First of three exercises on the model of the repository at commit 33a4886. In the reference model, after a cut of the policy rate, households with little liquidity raise their consumption more than the others. This folder builds an alternative model in which the ranking is reversed, while aggregate consumption, the average income of each wealth group and 16 probabilities of a rise and of a fall of income remain those of the reference. The folder `redditi_annui` asks which observations on annual income make such a reversal more costly, and the folder `spec3` measures the same quantities in household surveys. This folder contains simulations of the model only.

## Experiment

Households are assigned to two wealth groups according to the bonds with which they enter the quarter of the shock. Group 1 contains those with bonds worth less than one month of average income, group 2 the others. Group 1 contains 59.6 percent of households in `liquid` and 22.9 percent in `total`, and every household remains in its group. The consumption response of a group is the percentage change of its consumption in quarters 0 to 3 relative to the path of the same group without the shock.

The quarterly transition matrix of the reference coincides with the exponential of a matrix of rates whose non-zero elements off the diagonal connect adjacent states. Income therefore moves as a continuous-time chain observed after one quarter, with 12 rates between 0.017 and 0.104 per quarter. In the alternative model each rate may vary by group and by quarter and is constant within the quarter, and the quarterly probabilities are the exponential of the new matrix of rates. Frydman and Singer (1979) show that the transition matrices of birth-death processes with time-varying rates are the nonsingular totally positive stochastic matrices. The specification is the subset with rates that are constant within the quarter.

In each of the 64 quarters the alternative model must reproduce the aggregate consumption of the reference and the average income of each group, and for each group the probabilities that the income of a household is above or below its initial level by at least 8 percent after 3, 6, 9 and 12 months. The difference between the responses of group 1 and group 2 must equal minus one third of that of the reference. The rates may differ from the reference by at most 2.5 percent in `liquid` and 10 percent in `total`, the quarterly probabilities by at most 10 and 30 percent. These limits were chosen in the course of feasibility trials.

The distance from the reference is the relative entropy $`\mathcal{D}(\tilde p\,\|\,p)`$ defined in the main README, computed on the quarterly histories of the earnings states with the shares of the alternative model. With $`N`$ independent histories, telling the two models apart with an error of 5 percent requires about $`N \simeq 5.41/\mathcal{D}`$ histories in the normal approximation.

## Results

| Parameterisation | Economy | Group 1, little liquidity | Group 2, more liquidity | Difference |
|---|---|---:|---:|---:|
| `liquid` | Reference | 0.4454 | 0.3028 | +0.1426 |
| `liquid` | Alternative | 0.3374 | 0.3849 | −0.0475 |
| `total` | Reference | 0.7648 | 0.2961 | +0.4687 |
| `total` | Alternative | 0.2200 | 0.3762 | −0.1562 |

Responses in percent, differences in percentage points, grid of 480 points for bonds and 64 quarters.

| Quantity | `liquid` | `total` |
|---|---:|---:|
| Distance $`\mathcal{D}`$ per household | 2.669 × 10⁻⁴ | 3.429 × 10⁻³ |
| Histories for an error of 5%, normal approximation | 20,276 | 1,578 |
| Histories for an error of 5%, exact calculation with equal prior probabilities | 20,311 | 1,594 |
| Largest relative change of a rate | 2.499% | 9.996% |
| Largest relative change of a quarterly probability | 9.774% | 29.939% |
| Largest absolute change of a quarterly probability, in points | 0.227 | 0.922 |
| Largest discrepancy in aggregate consumption, in points | 1.1 × 10⁻¹⁰ | 7.8 × 10⁻¹¹ |
| Largest relative discrepancy in the average income of the groups, in percent | 1.1 × 10⁻¹⁰ | 7.3 × 10⁻¹¹ |
| Largest discrepancy in the 16 probabilities, in points | 6.4 × 10⁻¹¹ | 1.1 × 10⁻¹² |

## Mechanism

The quantities reproduced are averages over households that the alternative model treats differently. In `liquid`, among the households of group 1, the alternative lowers by 0.169 percentage points the probability of a fall of income at 12 months for those who start from the 3 lowest states, which are 54.0 percent of the group, and raises it by 0.198 points for those who start from the other 4. In `total` the two changes are −0.258 and +1.065 points, with 80.5 percent of the group in the 3 lowest states. The changes cancel in the average of the group and not in its consumption, because the response of consumption to a change in risk depends on the income and on the bonds of the household.

## Files

| File | Content |
|---|---|
| `calcoli/joint.py` | Construction of the alternative model for one parameterisation, with the limits on rates and probabilities |
| `calcoli/birth_death.py` | Transition rates, local metric, transition matrices and storage of the solutions |
| `calcoli/moments.py` | Derivatives of average incomes and of the probabilities of a rise and of a fall |
| `calcoli/hank_annual_audit.py` | Steady state, groups, reference path, consumption responses and distance |
| `calcoli/hank_information.py` | Derivatives of consumption with respect to the interest rate, income and the transition matrices |
| `calcoli/hank_incidence.py` | Hashes of the modules of the model and derivatives of the reference path |
| `calcoli/grid.py` | Equilibrium with given transition matrices and residuals of the Euler equation |
| `calcoli/verify.py` | Check of the solutions: equilibrium, constraints, limits, changes by initial state and distance |
| `calcoli/check_tables.py` | Consumption responses and changes by group of initial states, from the saved files |
| `calcoli/discrimination.py` | Number of histories for an error of 5 percent |
| `calcoli/outputs/liquid_64_joint_0.025_0.1_0.npz`, `calcoli/outputs/total_64_joint_0.1_0.3_0.npz` | Solutions on the grid of 480 points and 64 quarters |
| `calcoli/outputs/audit-liquid-64.npz`, `calcoli/outputs/audit-total-64.npz` | Results of `verify.py` read by `check_tables.py` |

In the solutions, `Q` contains the transition matrices indexed by group, quarter, origin and destination, and `r` the relative change of each rate, in the order of `edges`. The matrix of rates is the sum of the matrices `basis` weighted by 1 + `r`. `K` is the distance $`\mathcal{D}`$, and `pre` and `post` are the responses of the two groups in the reference and in the alternative.

## Reproduction

The first three commands read only the saved files and require NumPy and SciPy.

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python calcoli/verify.py
python calcoli/check_tables.py
python calcoli/discrimination.py
```

To rebuild the solutions from the model, the modules `model.py` and `closure.py` of the repository at commit 33a4886 are needed, and the programs check their Git hashes. From the folder `controesempio` the variable `REPO` can be `..`. The replication writes to a new folder and takes about one minute.

```bash
export REPO=/path/to/the/repository
mkdir -p replica
for cal in liquid total
do
  python calcoli/joint.py --repo "$REPO" --calibration "$cal" --fine --out replica
  python calcoli/verify.py --repo "$REPO" --calibration "$cal" --fine --out replica
done
python calcoli/verify.py --out replica
python calcoli/check_tables.py --out replica
python calcoli/discrimination.py --out replica
```

Without `--fine` the programs use the grid of 120 points and 40 quarters. The calculations were run with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 and repeated with Python 3.13.18, NumPy 2.5.3 and SciPy 1.18.1. The reconstruction recovers the saved solutions within 10⁻⁸ in relative terms.

## Numerical checks and limits

- The check on the saved files rebuilds the transition matrices from the rates with the Poisson series, without the matrix exponential, recomputes the distance and verifies that the 3,431 minors of each quarterly matrix, computed in floating point, are positive.
- `verify.py` solves the equilibrium again with a second program, which shares with the first the household block of the repository, and recomputes consumption, average incomes and probabilities from the simulated distribution. The 99th percentile of the relative residuals of the Euler equation at the midpoints of the grid is 1.0 × 10⁻⁵ in `liquid` and 4.8 × 10⁻⁵ in `total`.
- The sign of the difference is imposed on the solver, and the result is the existence of an alternative model that satisfies all the constraints. The solutions are not necessarily the closest to the reference, and a failure of the solver under tighter limits does not prove that the reversal is impossible.
- The largest relative change of a quarterly probability concerns very small probabilities, 1.2 × 10⁻⁶ in `liquid` and 1.9 × 10⁻⁵ in `total`.
- Households know the new probabilities from the quarter of the shock. Uniqueness of the equilibrium is not proved.

## References

Frydman, H., and Singer, B. (1979). Total positivity and the embedding problem for Markov chains. *Mathematical Proceedings of the Cambridge Philosophical Society*, 86(2), 339-344.
