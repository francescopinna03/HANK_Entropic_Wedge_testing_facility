# Specification 3: liquidity by initial income

Scripts and aggregate results of the application to household surveys, 18-21 December 2026. It is the third of three exercises, after those of the folders `counterexample` and `annual_income`, and measures in the surveys the probabilities of a fall of income by liquidity and initial income that the folder `annual_income` studies in the model. The folder contains no microdata. The runs used scripts written in Italian, which are in the folder `spec3` of commit 0c756c6, with the original text files and tables. The scripts of the folder `code` are their English versions: names, messages and options are translated and the calculations are the same. On simulated outcomes and on synthetic files the two versions write the same numbers. The files of the folder `outputs` are English versions of the originals, with the same numbers.

## What is measured

Households are divided into four cells, by liquidity and by initial income: without liquidity and lower band, without liquidity and upper band, with liquidity and lower band, with liquidity and upper band.

- Liquidity. Ability of the household to meet an unexpected expense: variable HS060 in the Encuesta de Condiciones de Vida, variable c7010 in the Consumer Expectations Survey.
- Income band. The weighted bottom third of disposable household income, by year, against the upper two thirds. In the ECB survey, the two lowest quintiles against the other three.
- Timing in the Spanish survey. Each person is followed for three consecutive interviews of the same release. Liquidity is recorded at interview t. Income of year t, recorded at interview t+1, determines the band. Income of year t+1, recorded at interview t+2, gives the outcome.
- Main outcome. A fall of disposable household income of at least 8% between the two years, net of the growth of the aggregate of the survey.
- Regressor. Annual growth of the aggregate compensation of employees in Spain, deflated by the harmonised index of consumer prices.
- Equation. Weighted least squares with an indicator for each cell, indicators for the month of the interview and aggregate growth by cell. Variance clustered by year. Bootstrap clustered by year with 999 draws and seed 20261220.
- Sample. 142,855 sequences of three interviews, years t from 2004 to 2023. By cell: 23,776, 20,859, 22,020 and 76,200.

No response to a monetary policy shock is estimated in this folder.

## Runs

| Step | Script | Run | Nature |
|---|---|---|---|
| Specification 2 | `panel_spec2.py` | 18 December 2026, once | Earlier. Used here for the common functions |
| Opening | `opening_spec3.py` | 20 December 2026, 19:19:59-19:20:07, once | Design and reading fixed in advance |
| Dependence across years | `dependence_spec3.py` | 21 December 2026, 11:34:56-11:35:01, once | Decided after the opening |
| Income base | `income_base_spec3.py` | 21 December 2026, 12:43:54-12:44:24, once | Decided after the opening |
| Stated risk by cell | `ces_cells_spec3.py` | 21 December 2026 | Levels only, without time series |

The opening is the only run on the outcomes of the design fixed in advance, and its result stands as it is. The two later checks reopen the microdata once each, with SHA-256 digest, seed and rule of reading written down before the run.

## Scripts and SHA-256 digests

The digests are those of the scripts that were run.

| Script | Original | Digest of the original |
|---|---|---|
| `panel_spec2.py` | `pannello_spec2.py` | `57b607ab52b2d1077dc55a64b72e55bc0a6336b697c7bdf8661841e04b717ca4` |
| `panel_spec3.py` | `pannello_spec3.py` | `25a7bba6397a8f551edaef38d31f3424366bed05c32077fccd8a616e8b5e4a55` |
| `opening_spec3.py` | `apertura_spec3.py` | `815512a86f955dad6fe91bcd3ef01480b597e21ef52baa8c3990c7e85d504157` |
| `dependence_spec3.py` | `dipendenza_spec3.py` | `e2f6d073bbd3745487b4d59e4acec93dc95d2aee79e87e110a82b9ed3369c0f6` |
| `income_base_spec3.py` | `base_spec3.py` | `4f80cefa249dfe9b57a1995226d321d0d8b8ff6729a0e0acfe7592dd375b9d31` |
| `ces_cells_spec3.py` | `ces_celle_spec3.py` | `c5623f19da98e8aaa37e25559b83c8644841edef1cc4dd0a2a3f70e5579c17e5` |

## Aggregate results

In the folder `outputs`.

| File | Content |
|---|---|
| `opening_summary.txt`, `opening_log.txt`, `opening_results.json` | Opening: reading fixed in advance, levels and loadings by cell, costs of equalisation with two groups and with four cells |
| `dependence_summary.txt`, `dependence_results.json` | Estimates without one year at a time, jackknife errors by year, simulated critical values |
| `income_base_summary.txt`, `income_base_results.json`, `income_base_years.csv` | Equation with a different level for each cell up to 2008 and equation on the years from 2009 only |
| `ces_summary.txt`, `ces_cells.csv`, `ces_contrasts.csv`, `ces_files.csv` | Stated probability of a fall and of a rise of income of at least 8% by cell, Spain and other countries. Waves from 4 to 81 without wave 40 |
| `aggregates_es.csv` | Monthly Spanish series: unemployment rate, harmonised index of consumer prices, quarterly compensation of employees |

The JSON files store every number of the runs. Those of the opening and of the check on dependence are inputs of the later scripts, which stop if they do not recover them. The probabilities of the reference model that correspond to the stated probabilities of the ECB survey, by liquidity and by quintile of income, are in Section 7 of the main README.

### Terms used in the text files

| Term | Meaning |
|---|---|
| loading | change of an outcome, in points, for an increase of 1% of aggregate labour income |
| primary contrast | difference between the loadings of the lower and of the upper band among households without liquidity |
| between cut-offs | part of a loading due to the households whose income growth lies between the absolute and the relative cut-off |
| equalisation | alternative model in which the consumption responses of the two liquidity groups in the first year coincide |
| aggregates only | equalisation that keeps aggregate consumption and has no restriction on the loadings |
| `K0` | cost of the equalisation with aggregates only when all transition probabilities are free, the unit of the other costs |
| `K2`, `K4` | cost of the equalisation that keeps aggregate consumption when the loadings of the two groups or of the four cells must lie within the given radius of the centre |
| `G` | ratio of `K4` to `K2`, the gain from distinguishing the income bands |
| radius | distance from the centre in the metric of the covariance matrix of the estimated loadings |
| main and secondary exercise | centred on the reference model and centred on the estimated loadings |
| entry, additional cost | cost of bringing the model within the radius of the estimated loadings, and cost of the equalisation net of it |
| `N_K2`, `N_K4` | household histories needed to tell the alternative from the reference with an error of 5% |
| birth-death, free, README | classes of alternative models: transition rates between adjacent states, free transition probabilities, the two terms of the main README |

### Names used in the scripts and in the JSON files

| Name | Meaning |
|---|---|
| `without_low`, `without_high`, `with_low`, `with_high` | the four cells, in the order given above |
| `fall`, `rise`, `mean`, `jobloss` | the four outcomes |
| suffix `_abs` | direction in absolute terms, not relative to the aggregate |
| `loadings`, `se`, `estimate`, `ratio` | loadings, standard error, estimate, ratio of estimate to standard error |
| `primary`, `standardised`, `model_shares` | primary contrast, liquidity contrast with common band shares, liquidity contrast with the shares of the model |
| `opening`, `level_shift`, `base_2013` | equation of the opening, with a level shift up to 2008, on the years from 2009 only |
| `bands_`, `liquidity_`, `composition` | contrasts between bands, between liquidity groups, difference due to the composition by band |
| `equalise`, `entry`, `gap`, `radius` | equalisation, entry, gap, radius |
| suffix `/K0` | cost divided by `K0` |
| `sequences` | sequences of three interviews |
| `simulated` | seed of the simulated outcomes, empty in the runs on the true outcomes |

## Running the scripts again

Files that are not in the repository are needed.

- The person-year panel built from the anonymised microdata of the Encuesta de Condiciones de Vida, `silc_es_person_year.parquet`, digest `41fa23b4fc94e642a5010ad9f95a05c20e85a27396f602539fafc431dca403ca`.
- The files of the model read with `--models`, built from `model.py` and `closure.py` at commit 33a4886 in the parameterisations `liquid` and `total`, on 480 points and 64 quarters and on 120 points and 40 quarters. The runs used the same arrays with Italian field names.
- The microdata of the Consumer Expectations Survey in the folder `ces` under `HANK_DATA`.

The scripts that build the panel and the files of the model are not in this folder. The commands are run from the folder `code`.

```bash
python opening_spec3.py --core silc_es_person_year.parquet --aggregates ../outputs/aggregates_es.csv --models MODELS --out OUTPUT --seed 20261220 --B 999
python dependence_spec3.py --core silc_es_person_year.parquet --aggregates ../outputs/aggregates_es.csv --models MODELS --record ../outputs/opening_results.json --out OUTPUT --seed 20261220 --B 999
python income_base_spec3.py --core silc_es_person_year.parquet --aggregates ../outputs/aggregates_es.csv --models MODELS --record ../outputs/opening_results.json --dependence ../outputs/dependence_results.json --out OUTPUT --seed 20261220 --B 999
python ces_cells_spec3.py --out OUTPUT
```

`dependence_spec3.py` and `income_base_spec3.py` stop if they do not recover the numbers of the opening. They also stop if the imported scripts are not those of this folder. With the option `--simulated` and a seed the three scripts on the Spanish survey replace the true outcomes with simulated ones.

## Sources

- Instituto Nacional de Estadística, Encuesta de Condiciones de Vida, longitudinal and cross-sectional files of the anonymised microdata. Own elaboration with data from the website of the INE: www.ine.es.
- European Central Bank, Consumer Expectations Survey. The microdata are downloaded from the website of the ECB, which requires accepting its conditions of use. The scripts do not download them.
- Eurostat, for the series of `aggregates_es.csv`.
