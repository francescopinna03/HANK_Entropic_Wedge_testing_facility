# Diagnostics of distributional misspecification in HANK models

Code for the M.Sc. thesis of Francesco Pinna, Department of Economics and Finance, LUISS Guido Carli.

## Summary

**Question.** Heterogeneous-agent New Keynesian (HANK) models are commonly evaluated on their ability to reproduce the response of aggregate consumption to a monetary policy shock. As Werning (2015) and Acharya and Dogra (2020) show, the conclusions of these models depend on how the uninsured income risk of households moves with aggregate conditions. The thesis asks whether the responses observed after a monetary policy shock can reveal that a model describes this risk incorrectly, and for which households.

**Purpose.** The aim is a measure of how far a given model is from the data in this respect, expressed as the smallest change in the income process of households that reconciles the model with the observed responses, together with the part of the wealth distribution in which the change is needed. Such a measure tells the user of a model how much to trust its distributional conclusions, which are the ones that distinguish it from a representative-agent model.

**Method.** The alternatives to a solved reference model are the models that coincide with it except for the transition probabilities of household income in the quarters after the shock, which may differ across wealth groups. Among the alternatives that reproduce the observed responses, the method selects the one closest to the reference, with closeness measured by relative entropy, and reports its distance and the wealth groups in which the probabilities differ.

**State of the work.** On data simulated from the model, the response of aggregate consumption is not enough for the method, because it does not distinguish a change in income risk from the monetary impulse. Adding the consumption of the poorer half of households separates the two and identifies up to two wealth groups. Adding the income expectations of households by group, which the ECB Consumer Expectations Survey collects, identifies up to four wealth groups and tells a change in risk from a change in expected income. With expectations, the consumption of the poorer half, for which the euro area has no public source, is no longer needed. The application to euro-area data is the next step.

## 1. Reference model

Time is discrete and a period is a quarter. The economy is populated by a continuum of households of measure one, a government and a monetary authority, and has no aggregate uncertainty. It rests in its steady state until quarter 0, when an unanticipated monetary policy shock occurs, and from then on households know the path of every aggregate variable.

### Households

A household enters quarter $`t`$ with $`b_t`$ units of a one-period real bond and with an earnings state $`e_t`$. The earnings state takes one of $`n`$ values and follows a Markov chain with transition probabilities $`p(e' \mid e)`$, independent across households. Markets are incomplete, since the bond is the only asset and borrowing is not allowed. The household chooses consumption $`c_t`$ and bond holdings $`b_{t+1}`$ to solve

```math
\begin{aligned}
&\max \;\; \mathbb{E}_0 \sum_{t=0}^{\infty} \beta^{t}\, \frac{c_t^{\,1-\gamma}}{1-\gamma} \\[4pt]
&\text{subject to} \quad c_t + b_{t+1} = (1+r_t)\, b_t + \frac{e_t}{\bar e_t}\,(Y_t - T_t), \qquad b_{t+1} \ge 0 .
\end{aligned}
```

Here $`\beta`$ is the discount factor, $`\gamma`$ the coefficient of relative risk aversion, $`r_t`$ the real interest rate on bonds held from quarter $`t-1`$ to quarter $`t`$, $`Y_t`$ aggregate output, $`T_t`$ aggregate taxes and $`\bar e_t`$ the average earnings state across households. Labour is supplied inelastically, and each household receives the share $`e_t / \bar e_t`$ of aggregate after-tax income, so that the earnings state governs how income is divided among households while total income is determined in equilibrium. The optimal decisions $`c_t(b,e)`$ and $`b_{t+1}(b,e)`$ satisfy the Euler equation

```math
c_t(b,e)^{-\gamma} \;\ge\; \beta\,(1+r_{t+1}) \sum_{e'} p(e' \mid e)\; c_{t+1}\bigl(b_{t+1}(b,e),\, e'\bigr)^{-\gamma},
```

with equality whenever $`b_{t+1}(b,e) > 0`$.

Let $`\lambda_t(b,e)`$ denote the share of households that enter quarter $`t`$ with bonds $`b`$ and earnings state $`e`$. Aggregate consumption and average earnings are

```math
C_t = \sum_{b,e} \lambda_t(b,e)\, c_t(b,e), \qquad \bar e_t = \sum_{b,e} \lambda_t(b,e)\, e ,
```

and $`\bar e_t = 1`$ at all dates in the reference model.

### Prices, government and monetary authority

Output is produced with labour and is determined by demand. Prices are sticky, and inflation $`\pi_t`$, the growth rate of the price level between quarters $`t-1`$ and $`t`$, follows a New Keynesian Phillips curve

```math
\pi_t = \kappa \,\log\frac{Y_t}{\bar Y} + \beta\, \pi_{t+1},
```

where $`\bar Y`$ is steady-state output. Because labour supply is inelastic, the curve is imposed in reduced form, with its slope $`\kappa`$ as a parameter.

The government keeps the stock of bonds constant at $`B`$ and pays the interest with taxes, $`T_t = r_t B`$. Taxes are levied in proportion to earnings and are not distortionary.

The monetary authority sets the nominal interest rate $`i_t`$ on bonds held from quarter $`t`$ to quarter $`t+1`$ according to the rule

```math
i_t = \bar r + \phi\, \pi_t + v_t, \qquad r_{t+1} = i_t - \pi_{t+1},
```

where $`\bar r`$ is the steady-state real rate, $`\phi`$ the response to inflation and $`v_t`$ the monetary policy shock, and the second equation is the Fisher relation. The return $`r_0`$ equals $`\bar r`$, because the bonds held when the shock occurs were issued before it.

### Equilibrium

Given a path of the shock $`v_t`$, an equilibrium consists of paths of $`r_t`$, $`i_t`$, $`\pi_t`$, $`Y_t`$ and $`T_t`$, of decision rules $`c_t(b,e)`$ and $`b_{t+1}(b,e)`$ and of distributions $`\lambda_t`$ such that households optimise, the distribution evolves according to the decision rules and the transition probabilities, the Phillips curve, the policy rule, the Fisher relation and the government budget hold, and the goods market clears,

```math
C_t = Y_t .
```

The bond market then clears by Walras' law,

```math
\sum_{b,e} \lambda_t(b,e)\, b_{t+1}(b,e) = B .
```

The steady state is the equilibrium with $`v_t = 0`$ at all dates, in which aggregate after-tax income is normalised to one.

### Parameter values

Three parameterisations share $`\gamma = 2`$, $`\bar r = 0.01`$ per quarter, $`\kappa = 0.05`$ and $`\phi = 1.5`$.

| | Two-state example | Seven states, low wealth | Seven states, high wealth |
|---|---|---|---|
| Name in the code | `lab` | `liquid` | `total` |
| Earnings state | 0.70 or 1.30, with probability 0.075 of changing state in a quarter | logarithm follows an AR(1) with autocorrelation 0.966 and standard deviation 0.5, on seven states | as in the previous column |
| Discount factor $`\beta`$ | 0.970 | 0.954 | 0.975 |
| Bond supply $`B`$, in quarters of average income | 1.51 | 1.04 | 5.60 |
| Households at the borrowing limit | 19 percent | 29 percent | 13 percent |

The two-state example is deliberately simple and serves to understand the mechanisms, with a quarterly marginal propensity to consume out of a transfer of 0.80 in the poorest quartile of the wealth distribution and of 0.05 in the richest. In the other two parameterisations the AR(1) process has the parameters of McKay, Nakamura and Steinsson (2016) and is discretised on seven states with the method of Rouwenhorst (1995), the high-wealth bond supply follows their calibration, and the low-wealth bond supply equals the liquid assets of households in Kaplan, Moll and Violante (2018), 0.26 of annual output. In both, the discount factor is chosen to match the bond supply. With low wealth, 29 percent of households are at the borrowing limit, close to the 30 percent of households without liquid wealth that Kaplan, Moll and Violante report for the United States.

### Monetary policy shock

The shock used throughout is a cut of the nominal rate of 25 basis points per quarter, one percentage point at an annual rate, that decays at rate 0.8 per quarter, $`v_t = -0.0025 \times 0.8^{t}`$. In the two-state example consumption rises by 0.44 percent on impact, inflation by 11 basis points, and the real rate between quarters 0 and 1 falls by 18 basis points.

## 2. Alternative models

An alternative model has the same preferences, policy rule, bond supply and steady state as the reference model, and differs from it only in the transition probabilities of the earnings state. For 40 quarters from quarter 0 these may deviate from $`p`$, by an amount that depends on the wealth of the household and on the date, after which they return to $`p`$. In the reference model a monetary policy shock leaves the income process unchanged, and the alternatives are therefore models in which the income process moves after the shock, possibly in different ways along the wealth distribution.

Households are divided into $`J`$ groups of equal size according to their bond holdings, with $`J`$ equal to 1, 2, 4 or 8. With $`J = 4`$ the groups are the quartiles of the steady-state wealth distribution, except that the households at the borrowing limit are kept in the same group. For a household that leaves quarter $`t`$ with bond holdings in group $`j`$, the probability of moving from $`e`$ to a different state $`e'`$ is

```math
\tilde p_t(e' \mid e, j) \;=\; p(e' \mid e)\,\bigl(1+\Delta^{\mathrm{risk}}_{j,t}\bigr)\times
\begin{cases}
1+\Delta^{\mathrm{mean}}_{j,t} & \text{if } e' > e,\\[2pt]
1-\Delta^{\mathrm{mean}}_{j,t} & \text{if } e' < e,
\end{cases}
```

and the probability of remaining in $`e`$ is such that the probabilities sum to one.

- A change in income risk, $`\Delta^{\mathrm{risk}}_{j,t} > 0`$, makes every change of earnings state more likely, upwards and downwards alike, so that earnings become less persistent and next quarter's earnings more uncertain.
- A change in expected income growth, $`\Delta^{\mathrm{mean}}_{j,t} > 0`$, makes upward moves more likely and downward moves less likely.

A change in risk common to all groups leaves the distribution of earnings unchanged for the economy as a whole. Within a wealth group it also moves expected income, because earnings return faster towards their average, and expected income therefore rises in the poorest group, where low earnings prevail. The two types of change remain distinct, since a change in risk moves the expected earnings of households with low earnings and of those with high earnings in opposite directions, whereas a change in expected income growth moves them in the same direction.

Households know the path of these probabilities from quarter 0 and decide optimally given them, taking the probabilities of their own group as given. The Euler equation holds with $`\tilde p_t`$ in place of $`p`$, and the equilibrium conditions of Section 1 are unchanged. An alternative model is thus a perfect-foresight equilibrium of the same economy with a different income process. Because household income is the share $`e_t / \bar e_t`$ of aggregate income, a change of the income process redistributes income across households and leaves the determination of aggregate income to the equilibrium conditions.

Errors of specification of another kind, for instance in the borrowing limit, lie outside this class and are to be studied by changing the reference model.

## 3. Distance between an alternative and the reference

The distance of an alternative from the reference is the relative entropy (Kullback-Leibler divergence) of its income process with respect to the reference one, per household, cumulated over the quarters after the shock,

```math
\mathcal{D}(\tilde p \,\|\, p) \;=\; \sum_{t \ge 0}\; \sum_{j,\,e} \tilde\lambda_t(j,e) \sum_{e'} \tilde p_t(e' \mid e, j)\, \log\frac{\tilde p_t(e' \mid e, j)}{p(e' \mid e)} ,
```

where $`\tilde\lambda_t(j,e)`$ is the share of households that leave quarter $`t`$ in wealth group $`j`$ with earnings state $`e`$. Relative entropy is the expected logarithm of the likelihood ratio between the two models, and it measures how easily they can be told apart by observing the income histories of households. Hansen and Sargent (2008) translate it into a detection error probability, the probability of choosing the wrong model on the basis of the data. With $`N`$ independent household histories this probability is approximately $`\Phi\bigl(-\sqrt{N \mathcal{D}/2}\bigr)`$, where $`\Phi`$ is the standard normal distribution function. It equals one half when the two models are indistinguishable and falls towards zero as the distance grows.

For small deviations the distance is approximately quadratic,

```math
\mathcal{D}(\tilde p \,\|\, p) \;\approx\; \frac{1}{2} \sum_{t \ge 0} \sum_{j} \omega_j \Bigl[\bigl(\Delta^{\mathrm{risk}}_{j,t}\bigr)^2 + \bigl(\Delta^{\mathrm{mean}}_{j,t}\bigr)^2\Bigr],
```

where the weight $`\omega_j`$ is the number of changes of earnings state that originate in group $`j`$ in a quarter of the steady state, per household in the economy. A given percentage deviation is therefore farther from the reference in a group in which many changes of earnings state take place.

## 4. Method

The data are a vector $`\hat x`$ of responses to a monetary policy shock, estimated with error. The covariance matrix of the estimates, with one row and one column for each response, is written $`\mathrm{Var}(\hat x)`$. In the code the vector contains, in percentage deviation from the steady state,

- the response of aggregate consumption over 24 quarters,
- where the experiment includes it, the response of the consumption of the poorer half of households, those with bond holdings below the steady-state median, over 12 quarters,
- where the experiment includes them, the responses over 12 quarters of expected income one year ahead and of its standard deviation, averaged within groups of households.

Let $`x(\Delta, v)`$ denote the same vector computed in the equilibrium of the model with deviations $`\Delta`$ of the income process and path $`v`$ of the monetary policy shock, and let $`\hat v`$ be the path of the shock assumed by the researcher. The method solves

```math
\begin{aligned}
\min_{\Delta,\, v} \;\; & N\, \mathcal{D}\bigl(\tilde p(\Delta) \,\|\, p\bigr)
\;+\; \frac{1}{2} \sum_{t \ge 0} \Bigl(\frac{v_t - \hat v_t}{\sigma_v}\Bigr)^{2} \\[4pt]
& +\; \frac{1}{2}\, \bigl(\hat x - x(\Delta, v)\bigr)'\, \mathrm{Var}(\hat x)^{-1}\, \bigl(\hat x - x(\Delta, v)\bigr).
\end{aligned}
```

The first term is the distance of the alternative from the reference, multiplied by the number $`N`$ of independent household histories from which the two models are to be told apart. A larger $`N`$ makes deviations of the income process more costly relative to the fit of the responses. It is set to 8,000 in the experiments, and in an application it is a parameter to be fixed in advance (Section 7). The second term allows the monetary impulse to differ from the assumed one, at a cost governed by $`\sigma_v`$, set to 25 basis points. It represents an aggregate explanation of a gap between model and data, which competes with the distributional explanations. The third term penalises the part of the observed responses that the alternative does not reproduce, according to the precision of the estimates.

The method reports the minimised distance, with its detection error probability, and the division of the minimised objective among the monetary term, the wealth groups and the two types of change, which indicates where the model needs to be corrected. Since the closest alternative is selected, the distance is a lower bound, in the sense that no alternative closer to the reference reproduces the data while the true model may be farther. The statement holds when the responses are measured without error, and only approximately when they are estimated, because the selected alternative then also reproduces part of the estimation error. The source indicated by the method is the component with the largest share, after dividing each share by the largest value it can take for any data, a normalisation that prevents the components with a large effect on consumption from being selected by construction.

For the computation, the map $`x(\Delta, v)`$ is linearised around the reference equilibrium. Its matrix of derivatives with respect to changes announced for each future quarter is computed numerically, following the sequence-space approach of Auclert, Bardóczy, Rognlie and Straub (2021), and the distance is replaced by its quadratic approximation, so that the problem is quadratic and has a closed-form solution.

## 5. Experiments

Before turning to data, the method is tested on responses generated by the model itself, for which the correct answer is known. In each experiment a single disturbance is active, one of the following.

- the monetary policy shock of Section 1, or
- a change in income risk in one wealth group, $`\Delta^{\mathrm{risk}}_{j,t} = 0.15 \times 0.85^{t}`$, or
- a change in expected income growth in one wealth group, $`\Delta^{\mathrm{mean}}_{j,t} = 0.15 \times 0.85^{t}`$.

The equilibrium responses are computed without approximation and without estimation error and are handed to the method, which is asked to indicate the disturbance that generated them. An experiment is successful when the method indicates the correct source, wealth group and type of change, and its margin is the difference between the two largest normalised shares. The exercise is repeated for different sets of observed responses and for different numbers of wealth groups, in order to learn which observations are needed and how fine a division of the wealth distribution they support.

The table of Section 6 refers to the monetary policy shock and to a common variance of the responses, chosen so that the selected alternative reproduces on average 95 percent of them. As checks, the experiments with two types of change are repeated with a declared covariance matrix, which has standard errors of 0.2 percent for the consumption responses and 0.3 percent for the expectations and autocorrelation 0.9 across horizons, with a shock to the discount factor of households, $`\beta_t = \beta\,(1 + 0.005 \times 0.8^{t})`$, in place of the monetary policy shock, and with the responses net of the effect of the path of the real rate.

## 6. Results

In the table, a tick means that every experiment is successful, "group" means that the wealth group is always correct while the two types of change are confused, and a cross means that at least one experiment is assigned to the wrong source or group. The three entries of each cell refer to 1, 2 and 4 wealth groups. An asterisk marks a tick that is not robust, because in at least one check of Section 5 an experiment fails or the smallest margin is below 0.10.

| Observed responses | Two-state example | Seven states, low wealth | Seven states, high wealth |
|---|---|---|---|
| **Changes in income risk only** | | | |
| Aggregate consumption | ✗ ✗ ✗ | ✗ ✗ ✗ | ✗ ✗ ✗ |
| Aggregate consumption and consumption of the poorer half | ✓ ✓ ✗ | ✓ ✓ ✗ | ✓ ✓ ✗ |
| **Changes in income risk and in expected income** | | | |
| Aggregate consumption and consumption of the poorer half | ✓\* group ✗ | ✗ ✗ ✗ | ✓\* ✗ ✗ |
| The same, with expected income and its standard deviation by group | ✓ ✓ ✓\* | ✓ ✓ ✓ | ✓ ✓ ✓\* |
| Aggregate consumption, with expected income and its standard deviation by group | ✓ ✓ ✓\* | ✓ ✓ ✓ | ✓ ✓ ✓\* |

**Aggregate consumption.** A rise in income risk common to all households lowers aggregate consumption, through precautionary saving, along a path that is almost proportional, with opposite sign, to the effect of the interest-rate cut. The uncentred correlation between the two responses is -0.72 in the two-state example and below -0.99 in the two seven-state parameterisations. With aggregate consumption alone, every change in income risk is attributed to monetary policy, in whichever wealth group it occurs.

**Consumption of the poorer half.** The interest-rate cut raises the consumption of the poorer half mainly in the first year, whereas a rise in income risk moves it along a different path, which in the low-wealth parameterisation is a decline that is still deepening after two years. The uncentred correlation between the two responses of this group is 0.15, 0.02 and -0.42 in the three parameterisations. With these data the method identifies the source and distinguishes up to two wealth groups.

**Risk and expected income.** When both types of change are allowed, consumption data do not tell them apart. In the two-state example the type of change is recovered only when the population is treated as a single group, and with two groups the wealth group is correct while the two types are confused. The seven-state parameterisations fail with one group under low wealth and beyond one group under high wealth. The two successes with one group are not robust, since in the two-state example an experiment fails in one check with the declared covariance matrix, and under high wealth the margin is 0.08 and experiments fail with the declared covariance matrix and with the shock to the discount factor.

**Income expectations.** When the data include expected income one year ahead and its standard deviation by group of households, source, wealth group and type of change are recovered with 1, 2 and 4 wealth groups in the three parameterisations and in all the checks. The expectations are grouped by wealth quartile in the two-state example and by quintile of earnings in the seven-state parameterisations, as the ECB Consumer Expectations Survey classifies households by income quintile. Since a quintile does not coincide with a set of earnings states, the households of a state that spans two quintiles are divided between them in proportion. With 4 groups and the declared covariance matrix the smallest margin is 0.08 in the two-state example and under high wealth and 0.29 under low wealth.

**Without the consumption of the poorer half.** Removing the consumption of the poorer half from these data does not change the outcome, and source, group and type of change are still recovered with 1, 2 and 4 wealth groups in the three parameterisations and in all the checks. The smallest margin is 0.46 with 1 and 2 groups, and with 4 groups and the declared covariance matrix it is 0.06 in the two-state example, 0.18 under low wealth and 0.03 under high wealth. The consumption of the poorer half therefore adds little to data that include expectations.

**Required precision.** The number of wealth groups must be fixed before looking at the data, since choosing it after seeing where the assignment succeeds would invalidate inference, as Leeb and Pötscher (2005) show. The code therefore computes from the model alone how precise the estimates must be. For a description with four wealth groups to be reliable, the consumption responses would need standard errors between 0.004 and 0.05 percent, an order of magnitude below those of typical estimates. Telling a change in risk from a change in expected income within a group, with 80 percent power at the 5 percent level, requires standard errors of the expectation data, in percent of expected income, between 0.4 and 2.3 in the two-state example and between 1.5 and 5.8 in the seven-state parameterisations. Without the consumption of the poorer half, the requirement under low wealth is between 2.0 and 2.5 with four groups and between 3.7 and 6.3 with two. For the average expectation of a group in a given month, this precision is within reach of a survey of several thousand households. The response of that average to a monetary policy shock is estimated on a sample that starts in 2020, and whether its standard error meets the requirement is an open question (Section 7).

## 7. Next step

The method is to be applied to the euro area with three sets of estimates.

- monetary policy shocks from the Euro Area Extended Monetary Policy Event-Study Database of Altavilla, Gürkaynak, Kind and Laeven (2026), which updates the database of Altavilla, Brugnolini, Gürkaynak, Motto and Ragusa (2019),
- the response of aggregate consumption to these shocks, estimated by local projections on quarterly national accounts together with its covariance matrix,
- the responses of expected income and of its standard deviation by income quintile, from the ECB Consumer Expectations Survey. Every month since April 2020 the survey asks households how they expect their net income to change over the next 12 months, as a point forecast and as a probability distribution, and classifies them by income quintile.

The consumption of the poorer half of households is not among these observations, which are those of the last row of the table of Section 6, because no public source measures consumption by wealth in the euro area at quarterly frequency. The public files of the survey report the change in household spending by income quintile, and their only monthly information on wealth is an indicator of sufficient liquidity.

The first application distinguishes one or two wealth groups, for which the margins of Section 6 are wide and the linear approximation is accurate. The number of groups and the number $`N`$ of household histories are fixed before the estimates are examined. The number of groups is chosen by comparing the standard errors of the estimates with the precision requirements of Section 6. Since the survey starts in 2020, the responses of expectations rest on a short sample, and their standard errors are the main unknown of the application. The value of $`N`$ is the size of the sample of households on which the income process of the reference model can be tested, and the results are reported for a range of values, because with a given covariance matrix of the responses they depend on it (Section 8).

The reference model is the low-wealth seven-state parameterisation, which matches the liquid wealth of households and the share of households without liquid wealth. It is also the parameterisation in which the linear approximation is least accurate. The error is concentrated in the consumption of the poorer half, which the first application does not use, and in the changes of expected income of the poorer groups when four groups are distinguished (Section 8). With one or two groups, the responses used in the application are approximated with errors of at most 4 percent for expectations and 12 percent for aggregate consumption. As a check, the application will be repeated with the high-wealth parameterisation as reference, in which the errors are below 6 percent.

A description with four wealth groups, a second reference model with a looser borrowing limit and an income process estimated on EU-SILC data are left for a later stage.

### Income risk by liquidity in the survey

A comparison in levels between the reference model and the survey requires no monetary policy shock, since it concerns the transition probabilities of the steady state. Every month the survey asks households whether they could meet an unexpected payment equal to one month of their income, counting savings, credit and loans from relatives. In the eleven countries 28 percent of respondents answer that they could not. In the model the same criterion selects the households that leave the quarter with bonds worth less than one month of average income, and the respondents without sufficient liquidity are compared with them, the remaining respondents with the other households. In the low-wealth parameterisation the first group is 60 percent of the population, about twice the share of the survey, a difference to which the absence of credit and of transfers between households in the model contributes.

The households exactly at the borrowing limit are 29 percent, a share close to that of the survey. A further 16 percent of households, however, hold bonds worth less than half a percent of average quarterly income, and a change of a few percent in the transition probabilities of either group moves many of them to the limit or away from it. With the limit as boundary between the two groups, the responses of the model to changes of 15 percent differ from their linear approximation by 68 to 203 percent, against 18 percent at most with the boundary at one month of income.

For each group the survey measures the probabilities of a fall and of a rise of income in three ways. Respondents state the probability that the net income of their household will fall or rise by 8 percent or more over the next 12 months. Every quarter the employed state the probability of losing their job within 3 months and the unemployed that of finding one. Since the survey is a panel, the employment status of the same respondents in the 3 following waves gives the realised frequency of the two events, an employed respondent being counted as having lost the job when unemployed in at least one of them and an unemployed respondent as having found one when employed in at least one of them.

The table describes each group relative to all households in the terms of Section 2. If all households fall with probability $`d`$ and rise with probability $`u`$, a group with probabilities $`d\,(1+\Delta^{\mathrm{risk}})(1-\Delta^{\mathrm{mean}})`$ and $`u\,(1+\Delta^{\mathrm{risk}})(1+\Delta^{\mathrm{mean}})`$ differs from them by a change in income risk $`\Delta^{\mathrm{risk}}`$ and a change in expected income growth $`\Delta^{\mathrm{mean}}`$, reported in this order.

| | Without sufficient liquidity | With sufficient liquidity |
|---|---|---|
| Reference model, income over a year | 0.00, 0.25 | 0.00, -0.37 |
| Stated probabilities, income over a year | 0.32, -0.10 | -0.13, 0.06 |
| Stated probabilities, employment over 3 months | 0.15, -0.20 | -0.01, 0.13 |
| Realised frequencies, employment over 3 months | 0.44, -0.31 | -0.14, 0.16 |

In the model the households with little liquidity are mostly those with low earnings, and because earnings return towards their average they are the most likely to see their income rise, while the households with more liquidity have high earnings and expect them to fall. In the survey the respondents without liquidity state higher probabilities of both a fall and a rise of income than the others, the first by a wider margin, and a higher probability of losing a job together with a lower probability of finding one. The realised frequencies agree with their statements on the loss of a job, since 4.7 percent of the employed among them are unemployed in at least one of the 3 following months, against 1.8 percent of the others, while the two groups find a job with the same frequency. The model therefore assigns to the poorer group the same amount of risk as to the rest of the population together with better prospects, whereas the three measurements assign to it more risk and worse prospects.

Measured against the reference model itself, the stated probabilities of income changes require all transition probabilities of the households without liquidity to be multiplied by 0.92, with upward moves multiplied by 0.78 and downward moves by 1.22, and those of the other households by 0.66, with upward moves multiplied by 1.49 and downward moves by 0.51. The relative entropy of the two changes is 0.003 and 0.020 per household and quarter, so that 289 and 41 households observed for one year suffice to tell the two income processes apart with an error probability of 10 percent. The distance is larger for the households with liquidity because the model, in which their earnings are high and return towards the average, gives them a probability of 21.0 percent of a fall of income within the year, while the corresponding respondents state 7.6 percent.

Stated probabilities and realised frequencies differ for the loss of a job and agree for the finding of one. On average the employed state a probability of 9.0 percent of losing their job within 3 months, while 2.5 percent of them are unemployed in at least one of the 3 following months, and 5.8 percent if the respondents who leave the labour force without retiring are counted as well. The unemployed state a probability of 27.0 percent of finding a job within 3 months, and 25.6 percent of them are employed in at least one of the 3 following months. Relative to the realised frequencies, the stated probabilities thus describe a riskier income with worse prospects, with a change in income risk of 1.32 and a change in expected income growth of -0.55 under the first measure of job loss, and of 0.30 and -0.19 under the second. The relative entropy between realised and stated probabilities is 0.032 per household and quarter in the first case and 0.007 in the second, and a household that compared the two on its own history of 10 years would mistake one for the other with probability 0.21 and 0.36. The stated probabilities also understate the distance between the two groups, as the third and fourth rows of the table show. Precautionary saving depends on the risk that households perceive, and the distribution of income across households on the realised frequencies. In the reference model and in the alternatives of Section 2 households know the transition probabilities, so that perceived and realised risk coincide.

The answers of the survey have a counterpart in the model outside the steady state as well. For each group and each quarter the code computes the probabilities that households assign to a rise and to a fall of their income by 8 percent or more over the next 12 months, allowing for the fact that their saving may move them to the other group during the year, together with their average forecast of income growth and the share of the group. The changes of the two probabilities are summarised by two readings. The risk reading is the average of their percentage changes, and the expected income reading is half the difference between the percentage change of the probability of a rise and that of the probability of a fall. The table reports the readings of the two groups, in percent, in the quarter in which the transition probabilities of one group change by 1 percent, the change then decaying by 15 percent per quarter.

| Change of 1 percent | Risk reading, without liquidity | Expected income reading, without liquidity | Risk reading, with liquidity | Expected income reading, with liquidity |
|---|---|---|---|---|
| Income risk, without liquidity | 0.60 | 0.03 | 0.02 | 0.01 |
| Income risk, with liquidity | 0.01 | 0.00 | 0.59 | -0.03 |
| Expected income growth, without liquidity | -0.03 | 0.82 | 0.01 | 0.02 |
| Expected income growth, with liquidity | 0.00 | 0.00 | 0.05 | 0.82 |

Each change moves almost only the reading of its own type in its own group, so that the four readings measure the four changes separately. The responses are below 1 percent because the change decays during the year and, in the case of risk, because a second change of earnings state can undo the first. The readings of the other group move little because few households cross the threshold of one month of income within the year. For changes of 15 percent in either direction, the exact responses differ from their linear approximation by 7 percent at most for the two readings, 4 percent for the forecast of income growth and 18 percent for the share of the group.

In the alternatives of Section 2 households know the changed probabilities and earnings evolve according to them. A second version keeps the decisions and the answers of households and lets earnings evolve according to the probabilities of the reference model, as when only the perception of the income process changes. The two versions coincide in the quarter of the change, in which the distribution of earnings is that of the steady state, and separate afterwards. After 3 quarters the expected income reading of the households without liquidity, when their expected income growth has changed, is 0.38 percent in the first version and 0.47 in the second, because in the first earnings have risen in the meantime and households with higher earnings assign a lower probability to a further rise.

In the model every change of earnings state moves income by a third or more, so that the two probabilities respond only to the transition probabilities and to the composition of the groups, and a change of aggregate income of a few percent leaves them unchanged. In the survey the probabilities are spread over all intervals of income growth, and a common shift of expected income moves those of the two extreme intervals. The readings above therefore measure the changes of the income process alone, and the effect of expected aggregate income on the stated probabilities remains to be added before model and survey are compared in their responses to a monetary policy shock.

The income process of the reference model is calibrated on individual earnings in the United States, while the question of the survey concerns the net income of the household, and the comparison of levels reflects this difference as well. The stated probabilities are averages of individual answers, and half of the employed answer zero to the question on job loss. The second measure of job loss also counts the respondents who move to study, to the care of the household or to inability to work, which the question need not cover, and neither measure records a spell of unemployment that begins and ends between two waves. The question on income does not state the base of the change. The figures above read it as income in 12 months relative to current income. If it is read as the income of the next 12 months relative to that of the last 12, the changes of earnings state that occurred during the last year already place 26 percent of the households of the model beyond 8 percent, against the 21 percent stated in the survey, and no change of the transition probabilities reconciles the two.

The folder `exercises/survey` reports the stated probabilities also by quintile of household income. The table compares them with the reference model, in which the quintiles are those of current earnings and an earnings state that lies across two quintiles is divided between them in proportion. The figures are the probabilities of a fall of income by 8 percent or more over the next 12 months, in percent, and those of the survey refer to the eleven countries from wave 28.

| Quintile of income | Reference model, without sufficient liquidity | Reference model, with sufficient liquidity | Survey, without sufficient liquidity | Survey, with sufficient liquidity |
|---|---:|---:|---:|---:|
| 1 | 6.5 | 8.3 | 14.3 | 9.3 |
| 2 | 11.0 | 12.8 | 13.8 | 7.8 |
| 3 | 15.1 | 15.1 | 12.6 | 7.6 |
| 4 | 17.1 | 20.2 | 12.1 | 6.7 |
| 5 | 20.8 | 24.9 | 13.2 | 6.9 |

In the model the probability of a fall rises with earnings, because earnings return towards their average, and within a quintile the two groups have the same transition probabilities and differ only in their distribution over the earnings states of the quintile. The households without liquidity are therefore less likely to see their income fall than the others by 1.8 to 4.0 points in four quintiles, and equally likely in the third, which lies within one earnings state. In the survey they are more likely by 5.0 to 6.3 points in every quintile. The two groups also differ in their composition by income, since the two lowest quintiles contain 8 percent of the households with liquidity in the model and 33 percent in the survey. The probabilities of the model are stored in `results/results_survey.json` under `cells`, those of the survey in `exercises/survey/outputs/ces_cells.csv`.

The comparison is computed by `make results/results_survey.json` from the tables `survey_microdata.csv` and `survey_labour.csv` described in Section 9, on the eleven countries, from wave 31 and without wave 40, in which the probabilities assigned to the intervals of income growth are at odds with the point forecasts of the same respondents.

## 8. Limits

- The experiments carry no estimation error, and the precision requirements of Section 6 are the only link to the sampling properties of actual estimates. The requirement on the consumption responses is computed for changes in income risk only and without expectation data. Its extension to the data of the first application is the first task of the next stage.
- With a given covariance matrix of the responses, the outcome depends on $`N`$. With the data of the last row of the table and the declared covariance matrix, the experiments with 1 and 2 wealth groups are successful in the two seven-state parameterisations for values of $`N`$ from 500 to 80,000, with a smallest margin that falls from 0.46 at 8,000 to 0.03 at 80,000. Those with 4 groups fail at 80,000 under low wealth and from 20,000 under high wealth. With the common variance, which is chosen again for each $`N`$, the outcome does not change.
- Uniqueness of the equilibrium is not proved. The code checks that the policy rule satisfies the Taylor principle and that the linearised system of equilibrium conditions is invertible at the reference, with smallest singular value 0.36, 0.34 and 0.69 in the three parameterisations.
- For each experiment of Section 5 the code reports the distance between the exact response and its linear approximation, relative to the size of the exact response, separately for aggregate consumption, the consumption of the poorer half, expected income and its standard deviation. With the monetary policy shock as aggregate disturbance, the error is below 6 percent in the high-wealth parameterisation and at most 21 percent in the two-state example, apart from one small response with 59 percent. In the low-wealth parameterisation it is concentrated in the consumption of the poorer half, with errors of 11 percent for the monetary policy shock, up to 37 percent for changes in income risk and up to 95 percent for changes in expected income. On expectations and on aggregate consumption, with 1 and 2 wealth groups the errors are at most 4 and 12 percent, the figures of Section 7. With 4 groups they are of the same size for changes in income risk, whereas a change in expected income in either of the two poorer groups is approximated poorly, with errors between 30 and 137 percent. The experiments are computed without approximation, so the table of Section 6 already reflects these errors.
- The model classifies households by current earnings, whereas the survey classifies them by the net income of the household in the previous year.
- The Phillips curve is not derived from a problem of price setters, and labour supply is inelastic.
- Households treat the transition probabilities of their wealth group as given and do not take into account that their saving may move them to another group.
- In the household problem of the two-state example the exact distance, computed with households re-optimising, differs from its quadratic approximation by about 6 percent at most for deviations of the probabilities up to 15 percent and by 18 percent at most for deviations up to 60 percent. The approximation also omits a factor between 1.08 and 1.11, almost uniform across earnings states, with respect to the exact second-order term in discrete time, and neglects the interaction between the two types of change.

## 9. Code

| Location | Content |
|---|---|
| `src/` | modules of the model and of the method, reading of the data and style of the figures |
| `scripts/` | experiments, collection of the data, descriptive statistics and figures |
| `results/` | results of the experiments, one JSON file for each run |
| `data/` | public data and tables computed from the microdata of the survey |
| `figures/`, `docs/` | figures, and notes on the two-state example |
| `exercises/` | three exercises on the income process, each with its own code, outputs and README |

### Reproducing the results

```
pip install -r requirements.txt
make
python3 scripts/run_channels.py --closure hank
python3 scripts/run_channels.py --closure hank --expectations
HANK_CALIBRATION=liquid python3 scripts/run_channels.py --closure hank --expectations --groups income --sigma 0.2,0.3,0.9
HANK_CALIBRATION=liquid python3 scripts/run_channels.py --closure hank --expectations --groups income --sigma 0.2,0.3,0.9 --aggregate
HANK_CALIBRATION=liquid python3 scripts/run_channels.py --closure hank --expectations --groups income --sigma 0.2,0.3,0.9 --aggregate --households 80000
```

`make` runs the household block in isolation, the version with bond-market clearing and the HANK model in the two-state example, and takes a few minutes. The parameterisation is selected by the environment variable `HANK_CALIBRATION`, for instance `HANK_CALIBRATION=liquid python3 scripts/run_ge.py --closure hank`. The first two rows of the table of Section 6 are produced by `run_ge.py --closure hank`, the last three by `run_channels.py --closure hank`, with the options shown above for the expectations, with `--aggregate` to leave out the consumption of the poorer half and with `--households` to set $`N`$. The same script prints the error of the linear approximation for each block of responses.

### Data

```
python3 scripts/run_data.py --fetch
```

`run_data.py` collects the public data for the application of Section 7, writes them as tables in `data/` and prints descriptive checks on the shocks, on the calendar of the survey and on its published statistics. No response to a monetary policy shock is estimated at this stage. The files obtained from the ECB and from Eurostat are stored outside the repository, in the folder named by the environment variable `HANK_DATA` (by default `HANK_data` in the home directory), and `data/manifest.csv` records the address, the date of retrieval and the SHA-256 digest of each. Without options the script compares the stored files with the manifest and rebuilds the tables. With `--fetch` it first downloads the files that are missing, and with `--update` it downloads all of them again and reports how many rows of each table the new releases have added or revised.

| Table | Content | Source |
|---|---|---|
| `events.csv` | The monetary policy meetings of the Governing Council from January 1999 to June 2026. For each meeting, the change of the overnight index swap rates with maturities from 1 month to 2 years and of the 2-year German yield, in basis points, and of the Euro Stoxx 50 index, in percent, from before the press release to after the press conference, together with the quarter, the survey wave in progress and the next wave to start. Columns ending in `_pr` and `_pc` refer to the press release and to the press conference alone, and those ending in `_2019` to the earlier database. | Altavilla, Gürkaynak, Kind and Laeven (2026), Altavilla, Brugnolini, Gürkaynak, Motto and Ragusa (2019) |
| `quarterly.csv` | Consumption of households and of the non-profit institutions serving them and GDP, for the euro area with 20 members, seasonally and calendar adjusted, in volume and at current prices, the harmonised index of consumer prices with and without seasonal adjustment, the 3-month Euribor, the overnight rate (EONIA until the third quarter of 2019, the euro short-term rate plus 8.5 basis points afterwards) and the sum of the changes of `events.csv` over the meetings of each quarter. | Eurostat, ECB |
| `survey_aggregate.csv` | Published statistics of the Consumer Expectations Survey by month and by income quintile, for the six countries surveyed since 2020, until December 2023, and for the eleven countries surveyed since 2022. They cover the expected growth of household net income, expected inflation, and the expected and past growth of household spending. | ECB Data Portal |
| `survey_microdata.csv` | Statistics computed from the microdata of the survey by wave and by group of respondents, for the six countries in all waves and for the eleven countries from wave 28. The groups are the income quintiles (`q1` to `q5`) and the two answers to the question on liquidity, `l0` for the respondents who could not meet an unexpected payment equal to one month of household income and `l1` for those who could, and `share` is the weighted share of each group. The mean expected growth of household net income is computed as the ECB does, with the responses limited to the 2nd and 98th weighted percentiles of each country and wave. After rounding it coincides with the published mean in every cell for the eleven countries, and for the six countries in every cell outside January to May 2023, the months for which the ECB later corrected the weights of the Netherlands. The table also reports the share of point forecasts equal to zero, the number of probability distributions that sum to 100, the share of these placed on a single interval, and the average probability of eight intervals of income growth common to the questionnaires before and after July 2022, from a rise of 8 percent or more (`up_8`) to a fall of 8 percent or more (`down_8`). The interval columns of wave 40 are those of the files and are not reliable, because in that wave the intervals were shown in the wrong order, as the ECB confirmed on 18 December 2026. | Microdata of the survey, release of 23 October 2026 |
| `survey_labour.csv` | Employment and unemployment in the survey by wave and by the same groups and areas. The monthly files report the employment status of respondents from wave 32, in two months out of three, and the quarterly files report it in the remaining month, in the files used here from wave 13, together with the probability that the employed assign to losing their job within 3 months (`loss_stated`) and that the unemployed assign to finding one (`finding_stated`). For each wave the table gives the number of employed and unemployed respondents, the weighted share of the unemployed among them, the average stated probabilities, and the weighted shares of the employed who are unemployed one wave later (`loss_1`), three waves later (`loss_3`) or in at least one of the three following waves (`loss_within_3`), of the employed who in at least one of the three following waves are unemployed or out of the labour force without being retired (`exit_within_3`, computed on the respondents of `loss_within_3`), and of the unemployed who are employed one or three waves later (`finding_1`, `finding_3`) or in at least one of the three following waves (`finding_within_3`). The columns ending in `_seen` count the respondents observed again, on whom each share is computed. | Microdata of the survey, monthly and quarterly files, release of 23 October 2026 |
| `waves.csv` | First and last day of the survey waves from 4 to 81. The end of wave 24, printed in the guide as 5 January 2021, is entered as 5 January 2022. | Microdata guide of the survey, version 10 |

The microdata are read from the folder `ces` under `HANK_DATA` when the monthly files of the survey are there, together with the quarterly files if present, and the manifest records their digests. The code does not download them, because downloading them from the ECB implies accepting its conditions of use. Without them the script leaves `survey_microdata.csv` and `survey_labour.csv` unchanged.

### Names used in the code

| In this file | In the code |
|---|---|
| wealth group | region, `K` regions |
| change in income risk, $`\Delta^{\mathrm{risk}}`$ | `delta`, persistence, blocks `P1`, `P2`, ... |
| change in expected income growth, $`\Delta^{\mathrm{mean}}`$ | `drift`, blocks `D1`, `D2`, ... |
| monetary policy shock, discount factor shock | `eps`, `beta`, block `agg` |
| observed responses | moments |
| data without the consumption of the poorer half | `--aggregate` |
| expectations by quintile of earnings | `--groups income` |
| number $`N`$ of household histories | `NE`, `--households` |
| error of the linear approximation | `approximation` |
| experiment | injection |
| source indicated by the method | attribution |
| responses net of the effect of the real-rate path | `conditioned` |
| precision requirement | certificate, `required_se` |
| households without and with one month of average income in bonds | `liquidity_regions`, `l0`, `l1` |
| probabilities stated in the model, risk reading and expected income reading | `stated_moments` |
| version in which only the perception of the income process changes | `perceived_only` |

### Files

| Module in `src/` | Content |
|---|---|
| `model.py` | household problem, steady state, wealth groups, alternative transition probabilities, perfect-foresight paths, expected income by group, probabilities stated by the households of each liquidity group |
| `closure.py` | equilibrium with bond-market clearing, HANK equilibrium, linearised equilibrium systems |
| `entropic.py` | quadratic problem of Section 4, division of the minimised objective, detection error probability, precision requirement |
| `channels.py` | the two types of change and their experiments |
| `exact.py` | exact distance, at given decisions of households and with re-optimisation |
| `data.py` | download of the public data, comparison with the manifest, tables of `data/` |
| `plotstyle.py` | common style of the figures |

| Script in `scripts/` | Content |
|---|---|
| `run_all.py`, `run_micro.py` | experiments on the household block in isolation, with aggregate consumption and with the consumption of the poorer half |
| `run_ge.py` | experiments with one type of change, with bond-market clearing or in the HANK model (`--closure hank`) |
| `run_channels.py` | experiments with two types of change |
| `run_exact.py`, `run_exact_reopt.py` | comparison between exact and approximate distance |
| `economics.py`, `figures.py` | descriptive statistics and figures of the two-state example, and with `--survey` the comparison in levels between the reference model and the survey and the responses of the probabilities stated in the model |
| `run_data.py` | collection of the data and descriptive checks |

### Exercises on the income process

Three exercises ask which information on household income supports the conclusions of the model on the distribution of consumption responses. They use the model of commit 33a4886, and each has its own README with results, files, commands and limits.

| Folder in `exercises/` | Content |
|---|---|
| `counterexample/` | an alternative model with the same aggregate consumption, average income by wealth group and 16 probabilities of a rise and of a fall of income as the reference, in which the ranking of the consumption responses of the two groups is reversed |
| `annual_income/` | the distance of the alternatives in which the two groups respond equally, when the risk of a fall of annual income is restricted in one income band |
| `survey/` | probabilities of a fall of income by liquidity and initial income, and their relation with aggregate labour income, in the Spanish Encuesta de Condiciones de Vida, and stated probabilities by the same cells in the ECB Consumer Expectations Survey |

### Earlier versions kept in the code

Two simpler versions of the economy preceded the HANK model and remain available. One solves the household problem at a given path of the real rate, without market clearing, and the other lets the real rate clear the bond market with exogenous income. In both, household income is the earnings state itself, so that a change of the income process also changes aggregate income. With aggregate consumption and the consumption of the poorer half, the version without market clearing recovers the source with 1, 2 and 4 wealth groups, and the version with bond-market clearing with 1 and 4 groups. `docs/code_note.pdf` describes the former, and `docs/numerical_appendix.pdf` is an earlier numerical appendix on the same version.

## References

Acharya, S., and Dogra, K. (2020). Understanding HANK: Insights from a PRANK. *Econometrica*, 88(3), 1113-1158.

Altavilla, C., Brugnolini, L., Gürkaynak, R. S., Motto, R., and Ragusa, G. (2019). Measuring euro area monetary policy. *Journal of Monetary Economics*, 108, 162-179.

Altavilla, C., Gürkaynak, R. S., Kind, T., and Laeven, L. (2026). Monetary transmission with frequent policy events. *Journal of Monetary Economics*, 163, 103986.

Auclert, A., Bardóczy, B., Rognlie, M., and Straub, L. (2021). Using the sequence-space Jacobian to solve and estimate heterogeneous-agent models. *Econometrica*, 89(5), 2375-2408.

Hansen, L. P., and Sargent, T. J. (2008). *Robustness*. Princeton University Press.

Kaplan, G., Moll, B., and Violante, G. L. (2018). Monetary policy according to HANK. *American Economic Review*, 108(3), 697-743.

Leeb, H., and Pötscher, B. M. (2005). Model selection and inference: Facts and fiction. *Econometric Theory*, 21(1), 21-59.

McKay, A., Nakamura, E., and Steinsson, J. (2016). The power of forward guidance revisited. *American Economic Review*, 106(10), 3133-3158.

Rouwenhorst, K. G. (1995). Asset pricing implications of equilibrium business cycle models. In T. F. Cooley (ed.), *Frontiers of Business Cycle Research*. Princeton University Press.

Werning, I. (2015). Incomplete markets and aggregate demand. NBER Working Paper 21448.

## Contact

Francesco Pinna, Department of Economics and Finance, LUISS Guido Carli, francesco.pinna@studenti.luiss.it
