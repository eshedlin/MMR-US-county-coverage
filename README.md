# Kindergarten MMR coverage by US county, before and after COVID-19

English | [עברית](README.he.md)

A data analysis project by Eshed Lin, epidemiologist. The question: what happened to the share of kindergartners with two doses of MMR vaccine, at county level, from 2019-20 to 2024-25? And what can, and cannot, be said about Connecticut, which repealed non-medical exemptions in 2021?

The main value of the project is the working method, not only the finding: design decisions recorded before results, two rounds of independent AI-assisted review, each checked by re-running the numbers, and data and reasoning errors corrected before publication.

## Main findings

1,432 counties in 22 states that measure the same thing (2-dose MMR, kindergarten, county unit). 95% confidence intervals from resampling whole states.

| Measure | Estimate | 95% CI |
|---|---|---|
| Median county change | −3.0 percentage points | −3.9 to −2.3 |
| Counties below 2019-20 | 81.4% | 76.2% to 85.5% |
| Counties down 1 point or more | 73.0% | 65.9% to 79.4% |
| Counties down 2 points or more | 62.3% | 54.2% to 69.7% |

- **No recovery:** the gap from 2019-20 widened every year (−0.7, −1.4, −2.0, −2.8, −3.0 points).
- **The decline is not uniform:** state medians range from −9.0 points (Idaho) to 0 (Vermont), apart from Connecticut. Counties also differ within states, but measurement noise is of similar size, so single counties cannot be classified reliably.
- **Connecticut:** none of its 8 counties was below 2019-20 in 2023-24 (median +1.65 points, vs −2.8 elsewhere over the same window). The rise starts in 2022-23, when exemptions for pre-kindergarten children expired. This is a descriptive single-state case, consistent with an effect of the law but not evidence of one.
- **Who "rose"? Mostly small counties:** the counties classified as rising have half the median population of the others (11,841 vs about 25,000), and 43% have under 10,000 residents. Before COVID, one-year jumps were five times larger in counties under 10,000 than in counties over 250,000 (median 2.6 vs 0.5 points). Most of the apparent recovery is likely noise.
- **The decline is not explained by county income, poverty, education or rurality:** within states, only the 2019-20 baseline is clearly associated with the change (−0.47 points per baseline point, 95% CI −0.64 to −0.30); all socioeconomic coefficients have confidence intervals that include zero (n = 1,422 counties, 21 states; Connecticut excluded, see Data).

![Median change by year](out/fig_year_path.png)

![Median change by state](out/fig_by_state.png)

## Related work

The pattern here is not new. A state-level staggered difference-in-differences study found that total repeal of non-medical exemptions (California, New York, Maine, Connecticut) was associated with 2 to 4 points higher kindergarten coverage (Bald et al., 2025). The Johns Hopkins team that built this dataset noted that only those four states saw county-level increases (Dong et al., 2025). A medRxiv preprint, not yet peer reviewed, analysed Connecticut's 2021 repeal with interrupted time series and found coverage rising after the law (Benzaken et al., 2026). California's 2016 repeal has county-level difference-in-differences analyses (Nyathi et al., 2019; Richwine et al., 2019), and Maine's law has a school-level study of exemptions (Gromis & Faherty, 2026).

What this project adds is not a new finding but a reproducible check on open county data: a comparability rule set before results, an explicit test for regression to the mean, and placebo comparisons. The Connecticut result is consistent with the preprint, from a different data source.

## Data

- **Source:** Johns Hopkins CSSE, [MMR_data](https://github.com/CSSEGISandData/MMR_data) repository. The data are not stored here because the source repository has no licence file; `get_data.py` downloads them.
- **State selection:** only states that report 2-dose MMR for kindergarten at county level (30 states). Eight have no county with values in both 2019-20 and 2024-25, leaving 22.
- **Problems found and handled:** starred values (different method) removed; 4-digit county FIPS codes fixed; Connecticut's county series ends in 2023-24; California's 2017-18 and 2018-19 values are not 2-dose MMR data (checked against the state health department's report) and were removed. Full list in `verification.md` (Hebrew).
- **County characteristics:** USDA Economic Research Service county files (population 2023, median household income 2022, poverty ages 5 to 17 in 2023, share of adults with a bachelor's degree 2019-23, Rural-Urban Continuum Codes 2023; CC0). Connecticut's 8 counties do not match, because these files use Connecticut's new planning regions.

## Method

- **Primary outcome:** each county's change between 2019-20 and 2024-25 (Connecticut: 2023-24), in percentage points.
- **Uncertainty:** resampling whole states, because counties in the same state are not independent.
- **Checks:** leave one state out; alternative Colorado baseline; dropping states with documented reporting issues; state-weighted estimates; ending in 2023-24 for all states.
- **Secondary analysis:** classifying counties into four trajectories (declined and not recovered, dipped and recovered, rose, stable). The shares depend heavily on the threshold (not recovered: 73% at a 1-point threshold, 51% at 3 points), so they are descriptive only.
- **Connecticut:** baseline-adjusted comparison against each other state. Connecticut ranks first of 20 states, which is the strongest result this test can show (p = 0.05). No confidence interval is given, because none can be computed validly from a single treated state.

- **County characteristics:** group medians, population-size bands, and a within-state linear model of the change (state fixed effects, standard errors clustered by state). Associational only; characteristics are from 2019-23, not matched year by year.

## Limitations

- **Counties, not children:** only rates are available, with no numerators or denominators. A small county counts as much as a large one, and a median of counties is not a rate among children.
- **Representativeness:** the 22 states were selected by data availability, not sampled. Small counties are suppressed more often.
- **Reporting differs between states:** school surveys, registries, an optional survey (Oklahoma), and values capped at 95% (Vermont, Wisconsin).
- **Tennessee's baseline** was weighted by the dataset authors, not by the state.
- **Causality:** the analysis is descriptive. A state-level association between exemption repeal and higher coverage has already been reported (Bald et al., 2025); this project adds no causal identification.

## Reproduce

```
pip install -r requirements.txt
python get_data.py data
python analysis.py data out
python make_figures.py out
# county characteristics: first download the five USDA ERS CSV files into data/usda
python covariates.py out/county_change.csv data/usda out
```

## Files

| File | Content |
|---|---|
| `get_data.py` | Downloads the source data |
| `analysis.py` | The full analysis, from raw data to result tables |
| `make_figures.py` | The figures |
| `covariates.py` | County characteristics of the change groups (USDA ERS data) |
| `decisions.md` | Every decision, who made it and why (Hebrew) |
| `verification.md` | Reproduction, two review rounds, correction log, what was not verified (Hebrew) |
| `review_scripts/` | The reviewers' scripts, to reproduce the checks |
| `out/` | Result tables and figures |

## References

Bald, A., Gold, S., & Yang, Y. T. (2025). State repeal of nonmedical vaccine exemptions and kindergarten vaccination rates. *JAMA Pediatrics*. https://doi.org/10.1001/jamapediatrics.2025.4185

Benzaken, C., Moniz Ganem, J., Araujo, B. L., Aparicio-Llorente, C., Oliva, I. O., Wats, A., Hijano, D. R., & Oliveira, C. (2026). *Impact of Connecticut's 2021 repeal of religious vaccine exemptions on kindergarten vaccine coverage* [Preprint]. medRxiv. https://doi.org/10.64898/2026.06.19.26356105

Dong, E., Saiyed, S., Nearchou, A., Okura, Y., & Gardner, L. M. (2025). Trends in county-level MMR vaccination coverage in children in the United States. *JAMA*. https://doi.org/10.1001/jama.2025.8952

Gromis, A., & Faherty, L. J. (2026). School-entry vaccine exemptions in Maine before and after public law 154, 2018-2023. *Vaccine*, 128103.

Johns Hopkins University Center for Systems Science and Engineering. (2026). *MMR_data* [Data set]. GitHub. https://github.com/CSSEGISandData/MMR_data

Nyathi, S., Karpel, H. C., Sainani, K. L., Maldonado, Y., Hotez, P. J., Bendavid, E., & Lo, N. C. (2019). The 2016 California policy to eliminate nonmedical vaccine exemptions and changes in vaccine coverage: An empirical policy analysis. *PLOS Medicine*, *16*(12), e1002994. https://doi.org/10.1371/journal.pmed.1002994

Richwine, C. J., Dor, A., & Moghtaderi, A. (2019). *Do stricter immunization laws improve coverage? Evidence from the repeal of non-medical exemptions for school mandated vaccines* (NBER Working Paper No. 25847). National Bureau of Economic Research. https://doi.org/10.3386/w25847

U.S. Department of Agriculture, Economic Research Service. (n.d.). *County-level data sets* [Data set]. Retrieved December 1, 2026, from https://www.ers.usda.gov/data-products/county-level-data-sets/county-level-data-sets-download-data

U.S. Department of Agriculture, Economic Research Service. (n.d.). *Rural-urban continuum codes* [Data set]. Retrieved December 1, 2026, from https://www.ers.usda.gov/data-products/rural-urban-continuum-codes

## License

Code: MIT, see [LICENSE](LICENSE). The data are not included; see [Data](#data) for the source.
