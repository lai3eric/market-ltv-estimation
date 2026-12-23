# Market C | Estimating cumulative value through D360

[![Public verification](https://github.com/lai3eric/market-ltv-estimation/actions/workflows/verification.yml/badge.svg?branch=main)](https://github.com/lai3eric/market-ltv-estimation/actions/workflows/verification.yml)

Market C launched recently, so few users have reached day 360. How far can we reliably estimate cumulative Value to Date (VTD) per user for each of its eight acquisition segments? We use backtests and sensitivity checks to compare the production baseline with forecasts based on Market C’s own history or growth in two established markets, A and B.

**Only dune has a recommended day-360 estimate, at 44.38 per user.** Aurora reaches day 240. For borealis and cobalt, keep the observed losses through day 150. The four smaller segments lack a reliable starting value.

[Read the decision summary](delivery/summary.md) · [Explore the dashboard](https://lai3eric.github.io/market-ltv-estimation/) · [Open the analysis](delivery/market_c.ipynb) · [View the recommended curves (CSV)](delivery/results/recommended_vtd.csv)

## Key findings

**Observed values.** At each of 17 horizons from D7 to D360, we include only users who have reached that day. We retain losses and require at least 500 eligible users to recommend the observed mean.

**Forecasts.** Only 116 dune users in C have reached D360. To forecast their segment’s value, we start with the D210 mean for 643 users (42.55) and add Market A’s gain for dune from D210 to D360 (1.83). That gives **44.38 per user**.

![Recommended coverage across eight segments and 17 horizons. Market C supports 43 observations. Market A adds two aurora and five dune forecasts.](delivery/results/recommended_vtd.png)

**V2 recommends 50 of 136 segment–horizon pairs.** Backtests support conditional forecasts for aurora and dune under the assumption that Market A’s absolute gains transfer to C. The 86 blanks indicate insufficient evidence. Leave them blank when using the results.

| View | Values | Coverage | Interpretation |
|---|---:|---:|---|
| [V1 · Baseline](delivery/market_c.ipynb#baseline) | 68 / 136 | 50.0% | The production baseline applies a running maximum that turns six losses positive. |
| **[V2 · Recommendation](delivery/market_c.ipynb#recommendation)** | **50 / 136** | **36.8%** | Retain 43 signed observations and add seven conditional forecasts. |
| [V3 · Scenarios](delivery/market_c.ipynb#scenarios) | 116 / 136 | 85.3% | Add 18 model extensions to V2. The total also includes **48 external comparisons**. Exclude these from Market C totals. |
| [Planning](delivery/market_c.ipynb#planning) | 50 or 116 | Unchanged | Applying a running maximum to V2 or V3 can hide losses. |

No segment has 500 eligible users at D360. **Recheck dune at D240 first.** The 477 eligible users average 36.20 against a forecast of 44.17. Reassess once 500 users qualify.

## Explore the results

Use the [interactive dashboard](https://lai3eric.github.io/market-ltv-estimation/) to compare the three versions by segment and day, and see why each value is recommended, extended or withheld.

[![Dashboard showing V2 for dune, with a forecast of 44.38 at D360 and its backtest error beside the V1 baseline.](docs/dashboard.png)](https://lai3eric.github.io/market-ltv-estimation/)

The dashboard is a fixed copy of the published results. Rebuilding the notebooks does not update it.

## Reading guide

The notebooks include saved outputs. You can review all findings without the private input files. If a viewer opens a notebook at the top, use its table of contents.

| Question | Start here |
|---|---|
| What should we use for each segment? | [Decision summary](delivery/summary.md) and [all 136 decisions](delivery/results/comparison.csv) |
| How was 44.38 calculated? | [Main analysis · V2.4 worked examples](delivery/market_c.ipynb#recommended-matrix) |
| Who qualifies, and how much can one user change the result? | [Population appendix · Coverage](delivery/population.ipynb#coverage) and [sensitivity](delivery/population.ipynb#sensitivity) |
| Why do different methods win different backtests? | [Validation appendix · Section 4](delivery/validation.ipynb#ranking) and [validation conclusions](delivery/validation.ipynb#conclusions) |
| What did the analyst challenge and verify? | [Ten AI collaboration cases](delivery/prompts.md) and [verification](#verification) |
| How are estimates calculated and tested? | [Curve calculations](delivery/curves.py) · [Validation methods](delivery/evidence.py) · [Automated tests](tests/test_verification.py) |

## Reproduce the analysis

### 1. Install dependencies

Use Python 3.12 and uv. From the repository root, install the locked dependencies.

```sh
uv sync --locked --group dev
```

For full verification and reproduction, place both supplied files beside this README. Without the extracts, you can still run the published-file and synthetic checks in step 2.

| Input | Content |
|---|---|
| `market_c_user_level.parquet` | User segment, observed days and cumulative VTD at each horizon |
| `markets_ab_reference_curves.parquet` | A/B segment curves, counts and observed or extrapolated status |

<a id="verification"></a>

### 2. Verify the published results

On pull requests to `main` and pushes to `main`, [GitHub Actions](.github/workflows/verification.yml) runs the six public tests and checks all three notebooks for valid structure, execution counts and saved errors. The badge reflects these checks. The other eight tests require the supplied extracts to rebuild the curves.

Run the [pytest suite](tests/test_verification.py) **before running the notebook** so it checks the CSVs exactly as published.

```sh
uv run --locked pytest -v
```

| Inputs available | Expected outcome |
|---|---|
| Neither extract | 6 passed, 8 skipped. Synthetic cases check maturity, signed means and reference eligibility. Export checks compare the published matrices and detect a changed CSV. |
| Both extracts | 14 passed. The additional tests rebuild the results and check that the verifier identifies each of seven injected calculation errors. |

Supplying only one extract raises an error. The [Case 10 fault injections](delivery/prompts.md#case-10) change only in-memory copies or temporary files. Resolve any failures before proceeding.

### 3. Rebuild the results

With both extracts in place, launch JupyterLab from the repository root.

```sh
uv run --locked jupyter lab delivery/market_c.ipynb
```

Select the project’s Python kernel and run all cells. The final section verifies the estimates and **overwrites eight CSVs and two figures** in [delivery/results](delivery/results/). The two appendices run independently with the same inputs.

The notebooks read [segment decisions](delivery/policy.csv). [curves.py](delivery/curves.py) builds the curves and plots. [evidence.py](delivery/evidence.py) runs backtests and checks the calculations and exports.

### 4. Verify the regenerated results

Run the same suite again from the repository root.

```sh
uv run --locked pytest -v
```

Expect **14 passed**. The checks compare the regenerated CSVs with a fresh calculation. Forecast accuracy at D360 still requires mature observations.

## Reading the exports

| Output | Use |
|---|---|
| [recommended_vtd.csv](delivery/results/recommended_vtd.csv) | Start here for V2 recommendations by segment and day. |
| [comparison.csv](delivery/results/comparison.csv) | Trace all 136 decisions, including the reasons for withholding values. |
| [baseline_vtd.csv](delivery/results/baseline_vtd.csv) | Compare V2 with the production benchmark. |
| [All results](delivery/results/) | Explore extended scenarios, planning views and figures. |

<details>
<summary>Detailed field definitions and scenario assumptions</summary>

The [ember A](delivery/results/extended_ember_A.csv) and [ember B](delivery/results/extended_ember_B.csv) matrices differ only in ember’s external source. Neither source is preferred. Exclude rows labelled `External only` from C totals.

| Fields in [comparison.csv](delivery/results/comparison.csv) | Interpretation |
|---|---|
| `recommended_vtd`, `source`, `reason` | V2 value, origin and rationale. `Unavailable` here can coexist with a V3 scenario. |
| `extended_vtd`, `extended_method`, `evidence` | V3 value, method and evidence category for the ember A view. |
| `extended_ember_A`, `extended_ember_B` | Parallel V3 views. Choose one to avoid counting ember twice. |
| `alternative_method`, `alternative_vtd` | Read together. For aurora the alternative changes from a multiplier at D240 to holding D240 flat thereafter. |
| `bridge_factor_vtd`, `factor_path` | Aurora’s plotted multiplier starts at the V2 D240 estimate (54.43 at D360). The separate full path starts at D180 (75.07 at D360). |
| `local_slope_vtd`, `local_recent4_vtd` | Aurora’s slope from the full signed history, applied from D240, and dune’s four-point alternative (58.35 at D360). Both matrices keep dune at 44.38. |
| `planning_vtd`, `extended_plan_A`, `extended_plan_B` | Running maxima of V2 and the two V3 views, respectively. Gaps remain blank. |

</details>
